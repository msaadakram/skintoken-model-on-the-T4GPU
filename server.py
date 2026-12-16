"""Production FastAPI server for SkinTokens / TokenRig auto-rigging on NVIDIA T4."""

from __future__ import annotations

import asyncio
import gc
import logging
import os
import secrets
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import psutil
import torch
from fastapi import Depends, FastAPI, File, Form, HTTPException, Security, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from starlette.background import BackgroundTask

from bpy_worker import BpyWorkerClient
from src.data.transform import Transform
from src.data.vertex_group import voxel_skin
from src.model.tokenrig import TokenRig
from src.rig_package.info.asset import Asset
from src.tokenizer.parse import get_tokenizer
from src.tokenizer.spec import TokenizeInput

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("skintokens.server")

DEFAULT_CKPT = os.environ.get(
    "SKINTOKENS_CKPT",
    "experiments/articulation_xl_quantization_256_token_4/grpo_1400.ckpt",
)
MAX_UPLOAD_BYTES = int(os.environ.get("SKINTOKENS_MAX_UPLOAD_MB", "100")) * 1024 * 1024
API_KEY = os.environ.get("SKINTOKENS_API_KEY", "").strip()

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_bearer_scheme = HTTPBearer(auto_error=False)


async def verify_api_key(
    header_key: Optional[str] = Security(_api_key_header),
    bearer: Optional[HTTPAuthorizationCredentials] = Security(_bearer_scheme),
) -> None:
    """Enforce API key authentication when SKINTOKENS_API_KEY is configured."""
    if not API_KEY:
        return
    candidate = header_key or (bearer.credentials if bearer is not None else None)
    if not candidate or not secrets.compare_digest(candidate.strip(), API_KEY):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key. Provide header 'X-API-Key: <key>' or 'Authorization: Bearer <key>'.",
        )

SUPPORTED_INPUT_EXTS = {".glb", ".gltf", ".fbx", ".obj", ".dae", ".blend"}
OUTPUT_MEDIA_TYPES = {
    "glb": "model/gltf-binary",
    "gltf": "model/gltf+json",
    "fbx": "application/octet-stream",
}


class RiggingEngine:
    """Holds singleton TokenRig GPU models, headless bpy worker, and GPU lock."""

    def __init__(self, ckpt_path: str = DEFAULT_CKPT) -> None:
        self.ckpt_path = ckpt_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model: Optional[TokenRig] = None
        self.tokenizer = None
        self.transform: Optional[Transform] = None
        self.bpy_worker = BpyWorkerClient()
        self.gpu_lock = asyncio.Lock()
        self.loaded: bool = False
        self.load_time_s: Optional[float] = None
        self.load_error: Optional[str] = None
        self.jobs_completed: int = 0

    def load(self) -> None:
        t0 = time.perf_counter()
        try:
            ckpt = Path(self.ckpt_path)
            if not ckpt.exists():
                raise FileNotFoundError(
                    f"Checkpoint not found at {ckpt.resolve()}. Run `python download.py --model` first."
                )

            logger.info("Starting headless Blender (bpy) worker...")
            self.bpy_worker.start()

            if torch.cuda.is_available():
                torch.backends.cudnn.benchmark = True
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True

            logger.info("Loading TokenRig checkpoint %s onto %s...", ckpt, self.device)
            model = TokenRig.load_from_system_checkpoint(checkpoint_path=str(ckpt))
            model = model.to(self.device).eval()

            assert model.tokenizer_config is not None
            self.tokenizer = get_tokenizer(**model.tokenizer_config)
            self.transform = Transform.parse(**model.transform_config["predict_transform"])
            self.model = model
            self.loaded = True
            self.load_error = None

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            self.load_time_s = round(time.perf_counter() - t0, 2)
            logger.info(
                "TokenRig ready in %.2fs (dtype=%s, device=%s)",
                self.load_time_s,
                getattr(model, "compute_dtype", "unknown"),
                self.device,
            )
        except Exception as exc:
            self.loaded = False
            self.load_error = f"{type(exc).__name__}: {exc}"
            logger.exception("Failed to load TokenRig models at startup")
            raise

    def unload(self) -> None:
        self.loaded = False
        self.bpy_worker.stop()
        if self.model is not None:
            del self.model
            self.model = None
        self.tokenizer = None
        self.transform = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def run_rig_sync(
        self,
        input_path: Path,
        output_path: Path,
        *,
        use_transfer: bool = True,
        use_postprocess: bool = False,
        use_skeleton: bool = False,
        attach_animation: bool = False,
        cls_name: Optional[str] = "articulation",
        do_sample: bool = True,
        top_k: int = 5,
        top_p: float = 0.95,
        temperature: float = 1.0,
        repetition_penalty: float = 2.0,
        num_beams: int = 10,
        group_per_vertex: int = 4,
    ) -> Dict[str, Any]:
        if not self.loaded or self.model is None or self.transform is None:
            raise RuntimeError("Model is not loaded.")

        t_start = time.perf_counter()
        vertices_t = None
        normals_t = None
        res = None
        asset = None
        rigged_asset = None

        try:
            # 1. Load mesh in isolated bpy worker (keep scene open if transferring back)
            asset = self.bpy_worker.load(str(input_path), keep_scene=use_transfer)
            asset.cls = cls_name
            asset.path = str(input_path)

            # 2. Normalize and sample surface point cloud + normals
            self.transform.apply(asset=asset)
            if asset.sampled_vertices is None or asset.sampled_normals is None:
                raise ValueError("Failed to sample vertices/normals from input mesh.")

            # Optional existing skeleton conditioning
            skeleton_tokens = None
            if use_skeleton:
                if asset.parents is None or asset.joints is None:
                    raise ValueError(
                        "use_skeleton=True requested, but the uploaded 3D file has no existing skeleton."
                    )
                tok_in = TokenizeInput(
                    joints=asset.joints,
                    parents=asset.parents,
                    cls=asset.cls,
                    joint_names=asset.joint_names,
                )
                skeleton_tokens = self.tokenizer.tokenize(input=tok_in)

            vertices_t = torch.from_numpy(asset.sampled_vertices).float().to(self.device)
            normals_t = torch.from_numpy(asset.sampled_normals).float().to(self.device)

            # 3. GPU autoregressive rigging + FSQ-CVAE skin decoding
            t_infer0 = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            gen_kwargs: Dict[str, Any] = dict(
                max_length=2048,
                repetition_penalty=float(repetition_penalty),
                num_return_sequences=1,
                num_beams=int(num_beams),
                do_sample=bool(do_sample),
            )
            if do_sample:
                gen_kwargs["top_k"] = int(top_k)
                gen_kwargs["top_p"] = float(top_p)
                gen_kwargs["temperature"] = float(temperature)

            with torch.inference_mode():
                try:
                    res = self.model.generate(
                        vertices=vertices_t,
                        normals=normals_t,
                        cls=asset.cls,
                        skeleton_tokens=skeleton_tokens,
                        **gen_kwargs,
                    )
                except ValueError as gen_err:
                    if not do_sample and "No EOS token found" in str(gen_err):
                        logger.warning(
                            "Deterministic decoding hit max_length without EOS; retrying with sampling enabled."
                        )
                        fallback_kwargs = dict(
                            max_length=2048,
                            top_k=int(top_k),
                            top_p=float(top_p),
                            temperature=float(temperature),
                            repetition_penalty=float(repetition_penalty),
                            num_return_sequences=1,
                            num_beams=int(num_beams),
                            do_sample=True,
                        )
                        res = self.model.generate(
                            vertices=vertices_t,
                            normals=normals_t,
                            cls=asset.cls,
                            skeleton_tokens=skeleton_tokens,
                            **fallback_kwargs,
                        )
                    else:
                        raise

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            infer_s = time.perf_counter() - t_infer0
            peak_vram_mb = (
                round(torch.cuda.max_memory_allocated() / 1024**2, 1)
                if torch.cuda.is_available()
                else 0.0
            )

            if res.detokenize_output is None or res.skin_pred is None:
                raise RuntimeError(
                    "Model failed to decode a valid skeleton/skin sequence for this mesh."
                )

            joints_np = res.detokenize_output.joints
            parents_np = np.array(res.detokenize_output.parents)
            skin_np = res.skin_pred.detach().float().cpu().numpy()

            if np.isnan(joints_np).any() or np.isnan(skin_np).any():
                raise RuntimeError("Numerical instability (NaN) encountered in predicted rig.")

            rigged_asset = Asset.from_data(
                vertices=asset.vertices,
                faces=asset.faces,
                sampled_vertices=vertices_t.detach().float().cpu().numpy(),
                sampled_skin=skin_np,
                joints=joints_np,
                parents=parents_np,
                joint_names=res.detokenize_output.joint_names,
                cls=asset.cls,
                path=asset.path,
            )

            # Release GPU tensors before postprocessing / Blender export
            del vertices_t, normals_t, res
            vertices_t = normals_t = res = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # 4. Optional voxel skinning postprocessing
            if use_postprocess:
                voxel = rigged_asset.voxel(resolution=196)
                rigged_asset.skin *= voxel_skin(
                    grid=0,
                    grid_coords=voxel.coords,
                    joints=rigged_asset.joints,
                    vertices=rigged_asset.vertices,
                    faces=rigged_asset.faces,
                    mode="square",
                    voxel_size=voxel.voxel_size,
                )
                rigged_asset.normalize_skin()

            # 5. Export rigged (and optionally animated) 3D file in isolated bpy worker
            self.bpy_worker.export(
                source_asset=rigged_asset,
                export_path=str(output_path),
                use_transfer=use_transfer,
                target_path=str(input_path) if use_transfer else None,
                group_per_vertex=int(group_per_vertex),
                attach_animation=attach_animation,
            )

            if not output_path.exists() or output_path.stat().st_size == 0:
                raise RuntimeError("Exported 3D model file is missing or empty.")

            total_s = time.perf_counter() - t_start
            self.jobs_completed += 1
            num_joints = int(joints_np.shape[0])
            logger.info(
                "Rigged %s -> %s | joints=%d, infer=%.2fs, total=%.2fs, peak_vram=%.1fMB, anim=%s",
                input_path.name,
                output_path.name,
                num_joints,
                infer_s,
                total_s,
                peak_vram_mb,
                attach_animation,
            )
            return {
                "num_joints": num_joints,
                "infer_seconds": round(infer_s, 2),
                "total_seconds": round(total_s, 2),
                "peak_vram_mb": peak_vram_mb,
            }
        finally:
            if use_transfer:
                self.bpy_worker.clear_scene()
            del vertices_t, normals_t, res, asset, rigged_asset
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()


engine = RiggingEngine()


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.load()
    try:
        yield
    finally:
        logger.info("Shutting down TokenRig server and cleaning up resources...")
        engine.unload()


app = FastAPI(
    title="SkinTokens / TokenRig Auto-Rigging API",
    description="Single-mesh 3D auto-rigging API powered by VAST-AI SkinTokens (TokenRig) optimized for NVIDIA T4 GPU.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[
        "Content-Disposition",
        "X-Rig-Joints",
        "X-Rig-Inference-Seconds",
        "X-Rig-Total-Seconds",
        "X-Rig-Peak-VRAM-MB",
        "X-Rig-Animated",
        "X-Rig-Format",
    ],
)


def _memory_snapshot() -> Dict[str, Any]:
    proc = psutil.Process(os.getpid())
    vm = psutil.virtual_memory()
    info: Dict[str, Any] = {
        "ram": {
            "process_rss_mb": round(proc.memory_info().rss / 1024**2, 1),
            "system_used_mb": round(vm.used / 1024**2, 1),
            "system_available_mb": round(vm.available / 1024**2, 1),
            "system_total_mb": round(vm.total / 1024**2, 1),
            "system_percent": vm.percent,
        }
    }
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        info["vram"] = {
            "device_name": torch.cuda.get_device_name(0),
            "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
            "allocated_mb": round(torch.cuda.memory_allocated() / 1024**2, 1),
            "reserved_mb": round(torch.cuda.memory_reserved() / 1024**2, 1),
            "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
            "free_mb": round(free_b / 1024**2, 1),
            "total_mb": round(total_b / 1024**2, 1),
        }
    else:
        info["vram"] = None
    return info


@app.get("/health")
async def health() -> JSONResponse:
    cuda_available = torch.cuda.is_available()
    status_str = "ok" if engine.loaded else "unhealthy"
    payload = {
        "status": status_str,
        "auth_enabled": bool(API_KEY),
        "gpu_available": cuda_available,
        "model_loaded": engine.loaded,
        "model_checkpoint": engine.ckpt_path,
        "compute_dtype": str(getattr(engine.model, "compute_dtype", None)),
        "bpy_worker_alive": engine.bpy_worker.is_alive,
        "bpy_version": engine.bpy_worker.bpy_version,
        "gpu_busy": engine.gpu_lock.locked(),
        "load_time_seconds": engine.load_time_s,
        "jobs_completed": engine.jobs_completed,
        "load_error": engine.load_error,
        **_memory_snapshot(),
    }
    return JSONResponse(status_code=200 if engine.loaded else 503, content=payload)


@app.post("/rig", dependencies=[Depends(verify_api_key)])
async def rig_mesh(
    file: UploadFile = File(..., description="Input 3D model (.glb, .gltf, .fbx, .obj, .dae, .blend)"),
    output_format: str = Form("glb", description="Output 3D format: glb, gltf, or fbx"),
    use_transfer: bool = Form(True, description="Preserve original mesh textures, materials, and scale"),
    use_postprocess: bool = Form(False, description="Apply voxel-based skin weight postprocessing"),
    use_skeleton: bool = Form(False, description="Keep existing skeleton and predict skin weights only"),
    attach_animation: bool = Form(False, description="Attach a looping procedural idle/rig-test animation"),
    skeleton_class: str = Form("articulation", description="Skeleton style: articulation (universal), vroid (named humanoid), rignet, or auto"),
    do_sample: bool = Form(True, description="Use beam sampling (True = repo default; False = deterministic beam search, best with num_beams>=4)"),
    top_k: int = Form(5, ge=1, le=200),
    top_p: float = Form(0.95, gt=0.0, le=1.0),
    temperature: float = Form(1.0, gt=0.0, le=2.0),
    repetition_penalty: float = Form(2.0, ge=0.5, le=5.0),
    num_beams: int = Form(10, ge=1, le=20, description="Beam search width (1-4 faster, 10 highest quality)"),
    group_per_vertex: int = Form(4, ge=1, le=16, description="Max bone influences per vertex"),
):
    if not engine.loaded:
        raise HTTPException(
            status_code=503,
            detail=f"Model is not ready. Load error: {engine.load_error}",
        )

    fmt = output_format.strip().lower().lstrip(".")
    if fmt not in OUTPUT_MEDIA_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported output_format '{output_format}'. Supported: {sorted(OUTPUT_MEDIA_TYPES.keys())}.",
        )

    sk_cls = skeleton_class.strip().lower()
    if sk_cls not in ("articulation", "vroid", "rignet", "auto"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported skeleton_class '{skeleton_class}'. Supported: ['articulation', 'vroid', 'rignet', 'auto'].",
        )
    resolved_cls: Optional[str] = None if sk_cls == "auto" else sk_cls

    orig_filename = Path(file.filename or "model.glb").name
    in_ext = Path(orig_filename).suffix.lower()
    if in_ext not in SUPPORTED_INPUT_EXTS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported input file format '{in_ext or '<none>'}'. "
                f"Supported extensions: {sorted(SUPPORTED_INPUT_EXTS)}."
            ),
        )

    tmp_dir = Path(tempfile.mkdtemp(prefix="skintokens_job_"))
    cleanup_immediately = True
    try:
        input_path = tmp_dir / f"input{in_ext}"
        stem = Path(orig_filename).stem or "model"
        out_filename = f"{stem}_rigged.{fmt}"
        output_path = tmp_dir / out_filename

        # Stream upload to disk with size limit to keep RAM flat
        total_bytes = 0
        with input_path.open("wb") as out_f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Uploaded file exceeds maximum allowed size ({MAX_UPLOAD_BYTES // (1024 * 1024)} MB).",
                    )
                out_f.write(chunk)
        await file.close()

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        # Serialize GPU inference & Blender work so only one job runs on T4 at a time
        async with engine.gpu_lock:
            stats = await asyncio.to_thread(
                engine.run_rig_sync,
                input_path,
                output_path,
                use_transfer=use_transfer,
                use_postprocess=use_postprocess,
                use_skeleton=use_skeleton,
                attach_animation=attach_animation,
                cls_name=resolved_cls,
                do_sample=do_sample,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                repetition_penalty=repetition_penalty,
                num_beams=num_beams,
                group_per_vertex=group_per_vertex,
            )

        cleanup_immediately = False
        headers = {
            "X-Rig-Joints": str(stats["num_joints"]),
            "X-Rig-Inference-Seconds": str(stats["infer_seconds"]),
            "X-Rig-Total-Seconds": str(stats["total_seconds"]),
            "X-Rig-Peak-VRAM-MB": str(stats["peak_vram_mb"]),
            "X-Rig-Animated": str(attach_animation).lower(),
            "X-Rig-Format": fmt,
        }
        return FileResponse(
            path=str(output_path),
            media_type=OUTPUT_MEDIA_TYPES[fmt],
            filename=out_filename,
            headers=headers,
            background=BackgroundTask(shutil.rmtree, tmp_dir, ignore_errors=True),
        )
    except HTTPException:
        raise
    except torch.cuda.OutOfMemoryError as exc:
        logger.error("CUDA OOM during rigging: %s", exc)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise HTTPException(
            status_code=500,
            detail=(
                "CUDA out of memory on T4 GPU. Try reducing `num_beams` (e.g. num_beams=4 or 1) "
                "or simplifying the input mesh."
            ),
        ) from exc
    except ValueError as exc:
        logger.warning("Invalid mesh or request error: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Internal error during rigging")
        raise HTTPException(
            status_code=500,
            detail=f"Rigging failed ({type(exc).__name__}): {exc}",
        ) from exc
    finally:
        if cleanup_immediately:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host=host, port=port, workers=1)
