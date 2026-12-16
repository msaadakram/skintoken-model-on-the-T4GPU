"""Isolated headless Blender (`bpy`) worker process.

Runs strictly without importing PyTorch/CUDA so that:
1. `bpy` always executes on the main thread of its own process.
2. There is no `bpy` + CUDA C++ destructor deadlock on process exit.
3. Malformed meshes that error or segfault inside Blender cannot crash
   the FastAPI server or evict the loaded GPU models.
4. Extra RAM overhead is minimal (~180 MB instead of duplicating Torch).
"""

from __future__ import annotations

import logging
import math
import multiprocessing as mp
import os
import traceback
from collections import defaultdict
from multiprocessing.connection import Connection
from typing import Any, Dict, Optional

logger = logging.getLogger("skintokens.bpy_worker")


def _compute_bone_depths(parents) -> list[int]:
    """Compute topological depth of each joint from the root (depth 0)."""
    n = len(parents)
    depths = [-1] * n
    for i in range(n):
        d = 0
        cur = i
        seen = set()
        while cur >= 0 and parents[cur] != -1 and cur not in seen:
            seen.add(cur)
            cur = int(parents[cur])
            d += 1
        depths[i] = d
    return depths


def _attach_idle_animation(
    parents,
    joint_names: list[str],
    num_frames: int = 60,
    fps: int = 24,
) -> None:
    """Attach a smooth looping idle/rig-test animation to the scene Armature.

    Applies gentle breathing/sway rotations in pose space while preserving the
    computed edit-bone hierarchy and rest pose.
    """
    import bpy  # type: ignore
    from mathutils import Euler, Vector  # type: ignore

    armatures = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
    if not armatures:
        raise RuntimeError("Cannot attach animation: no Armature found in scene.")
    armature_obj = armatures[0]

    # Estimate mesh height so root breathing bobbing is scale-appropriate.
    mesh_objs = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    height = 1.0
    if mesh_objs:
        zs = []
        for mobj in mesh_objs:
            for corner in mobj.bound_box:
                world_pt = mobj.matrix_world @ Vector(corner)
                zs.append(world_pt.z)
        if zs:
            height = max(max(zs) - min(zs), 1e-3)

    depths = _compute_bone_depths(parents)
    depth_by_name = {
        name: depths[idx]
        for idx, name in enumerate(joint_names)
        if idx < len(depths)
    }

    scene = bpy.context.scene
    scene.render.fps = fps
    scene.frame_start = 1
    scene.frame_end = num_frames

    armature_obj.animation_data_create()
    action = bpy.data.actions.new(name="IdleTest")
    armature_obj.animation_data.action = action

    # Keyframe evenly across a closed loop (frame 1 and num_frames + 1 match).
    key_frames = [1, 16, 31, 46, num_frames + 1]
    bob_amp = 0.015 * height

    for bone_idx, pbone in enumerate(armature_obj.pose.bones):
        depth = depth_by_name.get(pbone.name, 1)
        pbone.rotation_mode = "QUATERNION"
        sign = 1.0 if (bone_idx % 2 == 0) else -1.0
        phase_shift = 0.25 * depth

        if depth == 0:
            pitch_amp = math.radians(2.0)
            roll_amp = math.radians(1.5)
        elif depth <= 2:
            pitch_amp = math.radians(4.0)
            roll_amp = math.radians(3.0)
        else:
            pitch_amp = math.radians(6.0)
            roll_amp = math.radians(4.0)

        for frame in key_frames:
            t = 2.0 * math.pi * ((frame - 1) / float(num_frames))
            rx = pitch_amp * (math.sin(t + phase_shift) - math.sin(phase_shift))
            rz = roll_amp * sign * (math.sin(t + phase_shift * 0.5) - math.sin(phase_shift * 0.5))
            quat = Euler((rx, 0.0, rz), "XYZ").to_quaternion()

            pbone.rotation_quaternion = quat
            pbone.keyframe_insert(data_path="rotation_quaternion", frame=frame)

            if depth == 0:
                pbone.location = Vector((0.0, 0.0, bob_amp * math.sin(t)))
                pbone.keyframe_insert(data_path="location", frame=frame)

    scene.frame_set(1)


def _export_scene(export_path: str, attach_animation: bool, add_leaf_bones: bool = False) -> None:
    import bpy  # type: ignore

    os.makedirs(os.path.dirname(export_path) or ".", exist_ok=True)
    ext = os.path.splitext(export_path)[1].lower().lstrip(".")
    if ext in ("glb", "gltf"):
        export_format = "GLB" if ext == "glb" else "GLTF_EMBEDDED"
        bpy.ops.export_scene.gltf(
            filepath=export_path,
            export_format=export_format,
            export_animations=attach_animation,
        )
    elif ext == "fbx":
        bpy.ops.export_scene.fbx(
            filepath=export_path,
            check_existing=False,
            add_leaf_bones=add_leaf_bones,
            bake_anim=attach_animation,
            path_mode="COPY",
            embed_textures=True,
            mesh_smooth_type="FACE",
        )
    else:
        raise ValueError(f"Unsupported export format: .{ext}")


_CACHED_SCENE: Dict[str, Any] = {"path": None, "asset": None}


def _clear_cached_scene() -> None:
    _CACHED_SCENE["path"] = None
    _CACHED_SCENE["asset"] = None


def _handle_load(filepath: str, keep_scene: bool = False) -> Dict[str, Any]:
    from src.rig_package.parser.bpy import BpyParser, clean_bpy

    _clear_cached_scene()
    try:
        asset = BpyParser.load(filepath=filepath)
        if asset.vertices is None or asset.N == 0 or asset.faces is None or asset.F == 0:
            raise ValueError("Input 3D file contains no valid mesh geometry (0 vertices or 0 faces).")
        if keep_scene:
            _CACHED_SCENE["path"] = filepath
            _CACHED_SCENE["asset"] = asset
        else:
            clean_bpy()
        return {"ok": True, "asset": asset}
    except Exception:
        _clear_cached_scene()
        try:
            clean_bpy()
        except Exception:
            pass
        raise


def _handle_export(
    source_asset,
    export_path: str,
    use_transfer: bool,
    target_path: Optional[str],
    group_per_vertex: int,
    attach_animation: bool,
) -> Dict[str, Any]:
    import bpy  # type: ignore
    import numpy as np
    from scipy.spatial import cKDTree
    from src.rig_package.parser.bpy import (
        BpyParser,
        clean_bpy,
        estimate_similarity_transform,
        make_asset,
    )

    try:
        if use_transfer:
            if not target_path:
                raise ValueError("target_path is required when use_transfer=True")
            assert source_asset.matrix_local is not None
            assert source_asset.parents is not None

            # Reuse already-loaded Blender scene when target_path matches cached load (saves a full reload!)
            if _CACHED_SCENE["path"] == target_path and _CACHED_SCENE["asset"] is not None:
                target_asset = _CACHED_SCENE["asset"]
            else:
                target_asset = BpyParser.load(filepath=target_path)

            bpy.ops.outliner.orphans_purge(
                do_local_ids=True, do_linked_ids=True, do_recursive=True
            )
            for data_collection in (bpy.data.actions, bpy.data.armatures):
                for item in list(data_collection):
                    data_collection.remove(item)

            source_vertices = source_asset.vertices
            target_vertices = target_asset.vertices
            assert source_vertices is not None and target_vertices is not None

            target_asset.matrix_local = source_asset.matrix_local.copy()
            target_asset.matrix_basis = (
                source_asset.matrix_basis.copy()
                if source_asset.matrix_basis is not None
                else None
            )

            source_joints = source_asset.joints
            assert source_joints is not None
            T = estimate_similarity_transform(
                src=source_vertices, tgt=target_vertices, max_points=4096
            )
            source_joints_h = np.concatenate(
                [source_joints, np.ones((len(source_joints), 1))], axis=1
            )
            target_joints = (T @ source_joints_h.T).T[:, :3]
            target_asset.matrix_local[:, :3, 3] = target_joints
            target_asset.parents = source_asset.parents.copy()
            target_asset.lengths = (
                source_asset.lengths.copy() if source_asset.lengths is not None else None
            )
            target_asset.joint_names = (
                source_asset.joint_names.copy()
                if source_asset.joint_names is not None
                else None
            )

            if source_asset.skin is not None:
                if source_vertices.shape[0] == target_vertices.shape[0]:
                    # Fast check: when source & target came from the same mesh in identical vertex order,
                    # direct assignment avoids building a 350k-point KDTree and has zero lookup error.
                    sample_n = min(128, source_vertices.shape[0])
                    probe_idx = np.linspace(0, source_vertices.shape[0] - 1, sample_n, dtype=np.int64)
                    probe_src = source_vertices[probe_idx]
                    probe_src_h = np.concatenate([probe_src, np.ones((sample_n, 1))], axis=1)
                    probe_aligned = (T @ probe_src_h.T).T[:, :3]
                    scale = max(float(np.linalg.norm(target_vertices.max(axis=0) - target_vertices.min(axis=0))), 1e-6)
                    if np.max(np.linalg.norm(probe_aligned - target_vertices[probe_idx], axis=1)) < 1e-3 * scale:
                        target_asset.skin = source_asset.skin
                    else:
                        source_vertices_h = np.concatenate(
                            [source_vertices, np.ones((len(source_vertices), 1))], axis=1
                        )
                        aligned_src_verts = (T @ source_vertices_h.T).T[:, :3]
                        tree = cKDTree(aligned_src_verts)
                        _, idx = tree.query(target_vertices, k=1, workers=-1)
                        target_asset.skin = source_asset.skin[idx]
                else:
                    source_vertices_h = np.concatenate(
                        [source_vertices, np.ones((len(source_vertices), 1))], axis=1
                    )
                    aligned_src_verts = (T @ source_vertices_h.T).T[:, :3]
                    tree = cKDTree(aligned_src_verts)
                    _, idx = tree.query(target_vertices, k=1, workers=-1)
                    target_asset.skin = source_asset.skin[idx]

            export_asset_obj = target_asset
            make_asset(asset=export_asset_obj, group_per_vertex=group_per_vertex)
        else:
            clean_bpy()
            export_asset_obj = source_asset
            make_asset(asset=export_asset_obj, group_per_vertex=group_per_vertex)

        if attach_animation:
            joint_names = (
                export_asset_obj.joint_names
                if export_asset_obj.joint_names is not None
                else [f"bone_{i}" for i in range(export_asset_obj.J)]
            )
            _attach_idle_animation(
                parents=export_asset_obj.parents,
                joint_names=joint_names,
            )

        _export_scene(export_path=export_path, attach_animation=attach_animation)
        return {"ok": True, "export_path": export_path}
    finally:
        _clear_cached_scene()
        try:
            clean_bpy()
        except Exception:
            pass


def _worker_loop(conn: Connection) -> None:
    """Main loop running in the isolated `bpy` subprocess."""
    # Import bpy once on this subprocess's main thread.
    import bpy  # noqa: F401  # type: ignore

    conn.send({"ready": True, "bpy_version": bpy.app.version_string})

    while True:
        try:
            req = conn.recv()
        except EOFError:
            break

        if req is None or req.get("op") == "shutdown":
            break

        op = req.get("op")
        try:
            if op == "load":
                resp = _handle_load(req["filepath"], keep_scene=req.get("keep_scene", False))
            elif op == "clear":
                from src.rig_package.parser.bpy import clean_bpy
                _clear_cached_scene()
                clean_bpy()
                resp = {"ok": True}
            elif op == "export":
                resp = _handle_export(
                    source_asset=req["source_asset"],
                    export_path=req["export_path"],
                    use_transfer=req.get("use_transfer", False),
                    target_path=req.get("target_path"),
                    group_per_vertex=req.get("group_per_vertex", 4),
                    attach_animation=req.get("attach_animation", False),
                )
            elif op == "ping":
                resp = {"ok": True, "bpy_version": bpy.app.version_string}
            else:
                resp = {"ok": False, "error": f"Unknown op: {op}", "error_type": "ValueError"}
        except Exception as exc:
            resp = {
                "ok": False,
                "error": str(exc),
                "error_type": type(exc).__name__,
                "traceback": traceback.format_exc(),
            }
        conn.send(resp)

    # Exit immediately to avoid Blender guardedalloc atexit noise.
    os._exit(0)


class BpyWorkerClient:
    """Manages a single persistent, auto-restarting `bpy` subprocess."""

    def __init__(self) -> None:
        self._ctx = mp.get_context("spawn")
        self._proc: Optional[mp.Process] = None
        self._conn: Optional[Connection] = None
        self.bpy_version: Optional[str] = None

    def start(self, timeout: float = 30.0) -> None:
        if self._proc is not None and self._proc.is_alive():
            return
        self.stop()
        parent_conn, child_conn = self._ctx.Pipe()
        proc = self._ctx.Process(
            target=_worker_loop,
            args=(child_conn,),
            name="skintokens-bpy-worker",
            daemon=True,
        )
        proc.start()
        child_conn.close()

        if not parent_conn.poll(timeout):
            proc.kill()
            proc.join(timeout=5)
            parent_conn.close()
            raise RuntimeError("Timed out starting headless Blender (bpy) worker.")

        msg = parent_conn.recv()
        if not msg.get("ready"):
            proc.kill()
            proc.join(timeout=5)
            parent_conn.close()
            raise RuntimeError(f"Blender worker failed to initialize: {msg}")

        self._proc = proc
        self._conn = parent_conn
        self.bpy_version = msg.get("bpy_version")
        logger.info("Headless bpy worker started (pid=%s, bpy=%s)", proc.pid, self.bpy_version)

    @property
    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    def _call(self, payload: Dict[str, Any], timeout: float = 120.0) -> Dict[str, Any]:
        if not self.is_alive:
            self.start()
        assert self._conn is not None
        try:
            self._conn.send(payload)
            if not self._conn.poll(timeout):
                raise TimeoutError(f"Blender worker timed out after {timeout}s on op={payload.get('op')}")
            return self._conn.recv()
        except (EOFError, BrokenPipeError, TimeoutError) as exc:
            logger.error("Blender worker died or timed out (%s); restarting.", exc)
            self.stop()
            raise RuntimeError(f"Blender mesh processing failed: {exc}") from exc

    def load(self, filepath: str, keep_scene: bool = False):
        resp = self._call({"op": "load", "filepath": filepath, "keep_scene": keep_scene}, timeout=90.0)
        if not resp.get("ok"):
            raise ValueError(f"Failed to load 3D mesh ({resp.get('error_type')}): {resp.get('error')}")
        return resp["asset"]

    def clear_scene(self) -> None:
        if self.is_alive:
            try:
                self._call({"op": "clear"}, timeout=15.0)
            except Exception:
                pass

    def export(
        self,
        source_asset,
        export_path: str,
        use_transfer: bool = False,
        target_path: Optional[str] = None,
        group_per_vertex: int = 4,
        attach_animation: bool = False,
    ) -> str:
        resp = self._call(
            {
                "op": "export",
                "source_asset": source_asset,
                "export_path": export_path,
                "use_transfer": use_transfer,
                "target_path": target_path,
                "group_per_vertex": group_per_vertex,
                "attach_animation": attach_animation,
            },
            timeout=120.0,
        )
        if not resp.get("ok"):
            raise RuntimeError(
                f"Failed to export rigged mesh ({resp.get('error_type')}): {resp.get('error')}"
            )
        return resp["export_path"]

    def stop(self) -> None:
        if self._conn is not None:
            try:
                self._conn.send({"op": "shutdown"})
            except Exception:
                pass
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
        if self._proc is not None:
            self._proc.join(timeout=3)
            if self._proc.is_alive():
                self._proc.kill()
                self._proc.join(timeout=2)
            self._proc = None
