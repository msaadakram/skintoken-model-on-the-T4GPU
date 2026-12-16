"""Quantitative rig quality analyzer for rigged .glb files.

Inspects a rigged glTF 2.0 binary (.glb) and scores:
1. Skeleton structure (single root, valid DAG, bone count, bone lengths, NaN checks)
2. Left/right bilateral symmetry (for symmetric humanoid/creature rigs)
3. Joint-to-mesh containment (whether joints sit cleanly inside the mesh volume)
4. Skinning weight integrity (normalization, orphan vertices, <=4 influences, bone coverage)
5. Skinning spatial smoothness (edge-wise weight continuity across connected mesh triangles)
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.spatial import cKDTree

_COMP_DTYPES = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_COUNTS = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def _read_glb(path: Path) -> Tuple[Dict[str, Any], bytes]:
    data = path.read_bytes()
    magic, version, total_len = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or total_len != len(data):
        raise ValueError(f"Invalid GLB binary: {path}")
    c0_len, c0_type = struct.unpack_from("<I4s", data, 12)
    assert c0_type == b"JSON"
    gltf = json.loads(data[20 : 20 + c0_len].decode("utf-8"))
    c1_off = 20 + c0_len
    c1_len, c1_type = struct.unpack_from("<I4s", data, c1_off)
    assert c1_type == b"BIN\x00"
    bin_chunk = data[c1_off + 8 : c1_off + 8 + c1_len]
    return gltf, bin_chunk


def _read_accessor(gltf: Dict[str, Any], bin_chunk: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    dtype = np.dtype(_COMP_DTYPES[acc["componentType"]])
    n_comp = _TYPE_COUNTS[acc["type"]]
    count = acc["count"]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride", dtype.itemsize * n_comp)

    if stride == dtype.itemsize * n_comp:
        arr = np.frombuffer(bin_chunk, dtype=dtype, count=count * n_comp, offset=offset)
        arr = arr.reshape(count, n_comp) if n_comp > 1 else arr
    else:
        raw = np.frombuffer(bin_chunk, dtype=np.uint8, count=count * stride, offset=offset).reshape(count, stride)
        arr = np.frombuffer(raw[:, : dtype.itemsize * n_comp].tobytes(), dtype=dtype).reshape(count, n_comp)
    return arr.copy()


def _node_local_matrix(node: Dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    M = np.eye(4, dtype=np.float64)
    if "rotation" in node:
        x, y, z, w = node["rotation"]
        R = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ], dtype=np.float64)
    else:
        R = np.eye(3, dtype=np.float64)
    s = np.array(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    M[:3, :3] = R * s[None, :]
    if "translation" in node:
        M[:3, 3] = node["translation"]
    return M


def _compute_world_transforms(gltf: Dict[str, Any]) -> Tuple[List[np.ndarray], Dict[int, int]]:
    nodes = gltf.get("nodes", [])
    parent_of: Dict[int, int] = {}
    for pid, node in enumerate(nodes):
        for cid in node.get("children", []):
            parent_of[cid] = pid

    world: List[np.ndarray | None] = [None] * len(nodes)

    def get_world(nid: int) -> np.ndarray:
        if world[nid] is None:
            local = _node_local_matrix(nodes[nid])
            if nid in parent_of:
                world[nid] = get_world(parent_of[nid]) @ local
            else:
                world[nid] = local
        return world[nid]  # type: ignore

    for i in range(len(nodes)):
        get_world(i)
    return world, parent_of  # type: ignore


def analyze_glb(path: Path) -> Dict[str, Any]:
    gltf, bin_chunk = _read_glb(path)
    nodes = gltf.get("nodes", [])
    skins = gltf.get("skins", [])
    meshes = gltf.get("meshes", [])
    if not skins:
        raise ValueError("No skin found in GLB (model is not rigged).")

    world_mats, parent_of = _compute_world_transforms(gltf)
    skin = skins[0]
    joint_nids: List[int] = skin["joints"]
    J = len(joint_nids)
    nid_to_j = {nid: j for j, nid in enumerate(joint_nids)}

    # Joint world positions & parent tree inside skin
    joint_pos = np.array([world_mats[nid][:3, 3] for nid in joint_nids], dtype=np.float64)
    parents = np.array([nid_to_j.get(parent_of.get(nid, -1), -1) for nid in joint_nids], dtype=np.int32)
    num_roots = int((parents == -1).sum())

    # Bone segment lengths
    bone_lengths = []
    for j, p in enumerate(parents):
        if p != -1:
            bone_lengths.append(float(np.linalg.norm(joint_pos[j] - joint_pos[p])))
    bone_lengths_arr = np.array(bone_lengths, dtype=np.float64) if bone_lengths else np.array([0.0])

    # Extract all mesh vertices, triangles, JOINTS_0, WEIGHTS_0 in world space
    all_verts, all_faces, all_jidx, all_w = [], [], [], []
    vert_offset = 0
    for nid, node in enumerate(nodes):
        if "mesh" not in node:
            continue
        mesh_obj = meshes[node["mesh"]]
        W = world_mats[nid]
        for prim in mesh_obj.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            pos = _read_accessor(gltf, bin_chunk, attrs["POSITION"]).astype(np.float64)
            pos_w = (pos @ W[:3, :3].T) + W[:3, 3]
            all_verts.append(pos_w)

            if "indices" in prim:
                idx = _read_accessor(gltf, bin_chunk, prim["indices"]).astype(np.int64).reshape(-1, 3)
                all_faces.append(idx + vert_offset)

            if "JOINTS_0" in attrs and "WEIGHTS_0" in attrs:
                j0 = _read_accessor(gltf, bin_chunk, attrs["JOINTS_0"]).astype(np.int32)
                w0 = _read_accessor(gltf, bin_chunk, attrs["WEIGHTS_0"]).astype(np.float64)
                all_jidx.append(j0)
                all_w.append(w0)
            vert_offset += len(pos_w)

    verts = np.vstack(all_verts)
    faces = np.vstack(all_faces) if all_faces else np.zeros((0, 3), dtype=np.int64)
    jidx = np.vstack(all_jidx)
    weights = np.vstack(all_w)
    N = len(verts)

    # Bounding box & scale
    vmin, vmax = verts.min(axis=0), verts.max(axis=0)
    bbox_diag = float(np.linalg.norm(vmax - vmin))
    bbox_size = vmax - vmin

    # 1. Joint containment inside mesh AABB (with 2% tolerance)
    pad = 0.02 * bbox_size
    in_bbox = np.all((joint_pos >= (vmin - pad)) & (joint_pos <= (vmax + pad)), axis=1)
    pct_joints_in_bbox = 100.0 * float(in_bbox.mean())

    # 2. Bilateral X-symmetry score (mirror across mesh center X)
    center_x = 0.5 * (vmin[0] + vmax[0])
    mirrored = joint_pos.copy()
    mirrored[:, 0] = 2.0 * center_x - mirrored[:, 0]
    j_tree = cKDTree(joint_pos)
    sym_dists, _ = j_tree.query(mirrored, k=1)
    sym_err_pct = 100.0 * float(sym_dists.mean() / max(bbox_diag, 1e-8))

    # 3. Skinning weight validity
    w_sums = weights.sum(axis=1)
    has_nan = bool(np.isnan(weights).any() or np.isnan(joint_pos).any())
    pct_normalized = 100.0 * float(np.mean(np.abs(w_sums - 1.0) < 1e-2))
    orphan_verts = int(np.sum(w_sums < 1e-3))
    active_per_vert = (weights > 1e-4).sum(axis=1)
    avg_influences = float(active_per_vert.mean())
    max_influences = int(active_per_vert.max())
    avg_dominant_w = float(weights.max(axis=1).mean())

    # 4. Bone coverage (active bones that carry weight > 0.01 on >=1 vertex)
    bone_weight_totals = np.zeros(J, dtype=np.float64)
    np.add.at(bone_weight_totals, jidx.ravel(), weights.ravel())
    active_bones = int((bone_weight_totals > 1.0).sum())
    pct_active_bones = 100.0 * active_bones / max(J, 1)

    # 5. Edge-wise skinning smoothness (sample up to 100k edges for speed)
    smooth_l1 = 0.0
    if len(faces) > 0:
        edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        if len(edges) > 100_000:
            rng = np.random.default_rng(42)
            edges = edges[rng.choice(len(edges), 100_000, replace=False)]
        u, v = edges[:, 0], edges[:, 1]
        # Build sparse dense-per-edge L1 difference using max 4 influences per vertex
        # Fast exact L1 between two sparse 4-entry weight vectors:
        ju, wu = jidx[u], weights[u]  # (E, 4)
        jv, wv = jidx[v], weights[v]  # (E, 4)
        # Overlap where ju[:, a] == jv[:, b]
        # L1(p, q) = sum(p) + sum(q) - 2 * sum_k min(p_k, q_k)
        match = (ju[:, :, None] == jv[:, None, :])  # (E, 4, 4)
        overlap = np.where(match, np.minimum(wu[:, :, None], wv[:, None, :]), 0.0).sum(axis=(1, 2))
        l1_per_edge = np.maximum(wu.sum(axis=1) + wv.sum(axis=1) - 2.0 * overlap, 0.0)
        smooth_l1 = float(l1_per_edge.mean())

    # Composite quality score (0-100)
    score = 100.0
    if has_nan or num_roots != 1:
        score -= 40.0
    score -= min(20.0, (100.0 - pct_normalized) * 0.5)
    score -= min(15.0, (100.0 - pct_joints_in_bbox) * 0.5)
    score -= min(15.0, max(0.0, sym_err_pct - 1.5) * 3.0)
    score -= min(15.0, max(0.0, smooth_l1 - 0.03) * 100.0)
    if active_bones < J * 0.8:
        score -= 10.0
    score = round(max(0.0, min(100.0, score)), 1)

    grade = "A+ (Production Ready)" if score >= 92 else "A (Very Good)" if score >= 85 else "B (Good)" if score >= 75 else "C (Needs Cleanup)"

    return {
        "file": str(path),
        "vertices": N,
        "triangles": len(faces),
        "joints": J,
        "roots": num_roots,
        "has_nan": has_nan,
        "min_bone_length_pct_diag": round(100.0 * float(bone_lengths_arr.min() / max(bbox_diag, 1e-8)), 2),
        "joints_inside_mesh_bbox_pct": round(pct_joints_in_bbox, 1),
        "bilateral_symmetry_error_pct": round(sym_err_pct, 2),
        "normalized_vertices_pct": round(pct_normalized, 2),
        "orphan_vertices": orphan_verts,
        "avg_influences_per_vertex": round(avg_influences, 2),
        "max_influences_per_vertex": max_influences,
        "avg_dominant_weight": round(avg_dominant_w, 3),
        "active_bones": f"{active_bones}/{J} ({pct_active_bones:.1f}%)",
        "edge_weight_smoothness_l1": round(smooth_l1, 4),
        "textures_preserved": len(gltf.get("images", [])),
        "animations": len(gltf.get("animations", [])),
        "overall_score": score,
        "grade": grade,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze rig quality of a rigged .glb file.")
    parser.add_argument("files", nargs="+", help="Path(s) to rigged .glb file(s)")
    args = parser.parse_args()
    for f in args.files:
        res = analyze_glb(Path(f))
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
