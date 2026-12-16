# SkinTokens / TokenRig Deployment Plan (NVIDIA T4 GPU)

## 1. Environment & Repository Findings

- **Hardware detected**:
  - GPU: NVIDIA Tesla T4 (`sm_75`, Turing, 15,360 MiB VRAM), CUDA driver 13.0 (`580.82.07`).
  - System RAM: **12 GiB total** (~11 GiB available, **0 B swap**) — RAM is a tight constraint during checkpoint loading and multiprocessing.
  - Disk: 236 GiB available.
- **Repository cloned**: `/content/SkinTokens` (`VAST-AI-Research/SkinTokens`).
- **Model architecture & checkpoints**:
  - **TokenRig** (`experiments/articulation_xl_quantization_256_token_4/grpo_1400.ckpt`, 1,079.2 MB): Unified autoregressive rigging model combining a Michelangelo 3D point-cloud encoder, a Qwen3-0.6B Transformer backbone (config loaded from `models/Qwen3-0.6B`), and a frozen FSQ-CVAE skin decoder.
  - **SkinTokens FSQ-CVAE** (`experiments/skin_vae_2_10_32768/last.ckpt`, 464.7 MB): Discrete skin-weight autoencoder used to encode/decode per-bone skinning weights.
  - **Qwen3-0.6B config** (`models/Qwen3-0.6B`, config/tokenizer files only — `*.bin` and `*.safetensors` excluded by `download.py`).
- **Sample asset**: `examples/giraffe.glb` (6.1 MB).

---

## 2. T4 (`sm_75`) & Dependency Incompatibilities Identified

### A. GPU Precision & Attention Incompatibilities
Turing `sm_75` has **no native hardware BF16 Tensor Cores** and does **not support `flash-attn` v2/v3** (`sm_80+` required). All incompatible call sites found in the codebase:

| File | Current Behavior | T4 Patch |
| --- | --- | --- |
| `src/model/tokenrig.py` | Top-level `flash_attn` import (unused in file); `.to(torch.bfloat16)` on `vae`, `mesh_encoder`, `transformer`, `output_proj`; `llm_config.torch_dtype = torch.bfloat16`; `attn_implementation="flash_attention_2"`; `@torch.autocast(..., dtype=torch.bfloat16)` | Make `flash_attn` import optional with SDPA fallback; use `torch.float16` (controlled via helper/env so BF16 GPUs still work if desired); use `attn_implementation="sdpa"`; change autocast to `dtype=torch.float16`. |
| `src/model/skin_vae_model.py` | Top-level `flash_attn` import; `Perceiver.forward` casts `q` with `.type(torch.bfloat16)` and calls `flash_attn_func`; `@torch.autocast(..., dtype=torch.bfloat16)` | Replace `flash_attn_func` fallback with `F.scaled_dot_product_attention` (matching `attention_processor.py`); cast `q` to `k.dtype`; change autocast to `dtype=torch.float16`. |
| `src/model/skin_vae/autoencoders/miche_transformer_blocks.py` | `sdp_kernel(enable_flash=True, enable_math=True, enable_mem_efficient=False)` disables memory-efficient SDPA on T4, forcing slow high-VRAM math attention | Allow `enable_mem_efficient=True` (via `sdpa_kernel` or direct `F.scaled_dot_product_attention`) so T4 uses Cutlass/memory-efficient attention in FP16. |
| `src/model/michelangelo/models/modules/transformer_blocks.py` | Same `enable_mem_efficient=False` restriction in `flash_attention()` | Enable memory-efficient SDPA (`enable_mem_efficient=True`). |
| `src/model/michelangelo/models/tsal/sal_perceiver.py` | Maps checkpoint `dtype: "bfloat16"` string to `torch.bfloat16` | Remap `"bfloat16"` to `torch.float16` on pre-Ampere GPUs (`sm < 8.0`). |
| `src/server/spec.py` | Optional `hf_path` reload hardcodes `_attn_implementation="flash_attention_2"` and `torch_dtype=torch.bfloat16` | Change to `attn_implementation="sdpa"` and `torch.float16`. |
| `src/model/skin_vae/attention_processor.py` | Already falls back to `F.scaled_dot_product_attention` when `flash_attn_interface` is missing | Ensure matching `q/k/v` dtypes before SDPA. |

### B. Python, Blender (`bpy`), & Library Compatibility
- System Python is **3.13.18** with preinstalled `diffusers==0.43.0` (which removed `diffusers.models.normalization.LayerNorm`, causing an `ImportError` in `autoencoder_kl_tripo2.py` and `tripo2_transformer.py`) and `transformers==5.24.1` (major breaking changes).
- Blender Python module `bpy 4.2–4.5` (tested by SkinTokens) publishes Linux x86_64 wheels for **Python 3.11 (`cp311`)** only; Python 3.13 only has `bpy 5.3.1` (Blender 5.x API changes).
- **Resolution**: Create a dedicated Python 3.11 virtual environment via `uv venv --python 3.11` inside `/content/SkinTokens/.venv` with pinned compatible versions. No separate system Blender binary is required because the `bpy` PyPI wheel ships headless Blender 4.x directly.

---

## 3. Step-by-Step Execution Plan

### Step 1: Environment Setup (Phase 2.1)
1. Create `/content/SkinTokens/.venv` with Python 3.11 using `uv venv --python 3.11`.
2. Install PyTorch CUDA wheels compatible with T4 (`sm_75`) and CUDA 13.0 driver:
   - `torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0` from `https://download.pytorch.org/whl/cu128` (verify `sm_75` support immediately after install; fallback to `cu126` if needed).
3. Install SkinTokens and API server dependencies (explicitly **without** `flash-attn`):
   - `transformers>=4.57.0,<5.0`, `diffusers==0.35.2`, `bpy==4.3.0` (or `4.5.0` — verify `import bpy` + GLB/FBX I/O), `trimesh`, `open3d`, `fast-simplification`, `lightning`, `omegaconf`, `einops`, `python-box`, `addict`, `huggingface_hub`, `numpy>=1.26.0,<2.3`, `scipy`, `requests`, `tqdm`, `bottle`, `tornado`, `gradio`.
   - Server packages: `fastapi`, `uvicorn[standard]`, `python-multipart`, `psutil`.
4. Apply the minimal, clean FP16 + SDPA patches listed in Section 2A.

### Step 2: Checkpoint Downloads (Phase 2.2)
Download pretrained weights using `download.py --model` (from Hugging Face `VAST-AI/SkinTokens` and `Qwen/Qwen3-0.6B`):
- `experiments/skin_vae_2_10_32768/last.ckpt` (464.7 MB)
- `experiments/articulation_xl_quantization_256_token_4/grpo_1400.ckpt` (1,079.2 MB)
- `models/Qwen3-0.6B/` (config files only, no `.bin`/`.safetensors`)

### Step 3: Single-Mesh Verification & Profiling (Phase 2.3–2.4)
1. Run an end-to-end rigging test on `examples/giraffe.glb` (both standard export and `--use_transfer` texture/scale preservation).
2. Measure and log:
   - Model load time, peak RAM during load, steady-state RAM & VRAM.
   - End-to-end inference time, peak GPU VRAM (`torch.cuda.max_memory_allocated()`), and system RAM (`psutil`).
   - Verify whether `num_beams=10` (repo default) fits comfortably inside 15 GiB VRAM on T4 in FP16 + SDPA, and confirm output quality/stability (no NaN/Inf from FP16).
3. Inspect the output `.glb` (using `trimesh` / `bpy` / `pygltflib` or glTF JSON parsing) to verify valid:
   - Mesh vertices/faces (and preserved materials/textures when `use_transfer=True`).
   - Armature / skin joints hierarchy (`skins`, `nodes`, bone count > 0, valid parent tree).
   - Non-zero, normalized per-vertex skinning weights (`JOINTS_0`, `WEIGHTS_0`).

### Step 4: Memory Optimization Strategy (for 16 GB T4 VRAM & 12 GB RAM)
1. **Single-load startup lifecycle**: Load `TokenRig` (including frozen `SkinVAEModel`, `mesh_encoder`, `transformer`, `output_proj`), `tokenizer`, and `predict_transform` once during FastAPI `lifespan` startup in `torch.float16` + `.eval()`.
2. **Avoid duplicate RAM during checkpoint load**: Patch `ModelSpec.load_from_system_checkpoint` to free `ckpt` and `new_state_dict` immediately (`del ckpt, state_dict, new_state_dict; gc.collect()`) and avoid allocating unnecessary FP32 copies where possible.
3. **Avoid duplicate processes**: Instead of running PyTorch `DataLoader(num_workers=1)` + a separate `bpy_server.py` subprocess that also imports `torch` (wasting ~0.8–1.2 GB RAM), invoke mesh preprocessing/export directly via a dedicated single-threaded `bpy` executor (or single serialized worker thread — verified in Phase 2 for thread affinity on headless Linux) with `clean_bpy()` after every job.
4. **Serialized GPU execution**: Guard all GPU inference and `bpy` operations with an `asyncio.Lock` (single-worker queue) so concurrent requests queue safely without overlapping VRAM allocations or corrupting Blender scene state.
5. **Post-request cleanup**: Wrap inference in `with torch.inference_mode():`, explicitly delete intermediate tensors/assets, and run `gc.collect()` + `torch.cuda.empty_cache()` in a `finally:` block after every request (including errors/OOMs).

### Step 5: Output Formats & Animation Pipeline
- **Output formats supported by repo (`src/rig_package/parser/bpy.py`)**:
  - **`.glb`** (default, recommended): Binary glTF 2.0 containing mesh, materials/textures (with `use_transfer=True`), full skeleton hierarchy, skinning weights, and optional animations.
  - **`.gltf`**: JSON glTF 2.0 + embedded/external buffers.
  - **`.fbx`**: Autodesk FBX with armature, skinning weights, and embedded textures (note: Blender 4.2+ logs a deprecation caveat when exporting animations to FBX regarding rest-pose preservation; `.glb` is recommended for animated output).
  - Input formats accepted: `.glb`, `.gltf`, `.fbx`, `.obj`, `.dae`, `.blend`.
- **Animation support**:
  - SkinTokens/TokenRig natively outputs an **animation-ready rigged mesh** (skeleton + skinning weights), without built-in motion synthesis.
  - `src/rig_package/parser/bpy.py` (`make_asset` lines 677–708) already supports writing keyframed pose animations into `.glb`/`.fbx` via Blender `pose.bones`.
  - In `server.py`, we will support an optional boolean parameter `attach_animation: bool = False` (default `False` to return a clean rest-pose animation-ready rig). When `attach_animation=True`, we will attach a smooth, cyclic procedural idle/rig-test animation directly onto the generated `Armature` pose bones (preserving the exact computed edit-bone orientations/tails) before exporting, allowing immediate visual verification of skinning deformations in any 3D viewer.

### Step 6: FastAPI Server (`server.py`) & End-to-End Verification (Phases 3–4)
1. Implement `/content/SkinTokens/server.py` with:
   - `lifespan` startup/shutdown model loader.
   - `GET /health`: returns GPU name, CUDA availability, model load state, active queue lock state, VRAM allocated/reserved/total, and system RAM used/available/total.
   - `POST /rig`: accepts `file` (`multipart/form-data`) plus optional form fields (`output_format` in `glb`/`gltf`/`fbx`, `use_transfer`, `use_postprocess`, `use_skeleton`, `attach_animation`, `top_k`, `top_p`, `temperature`, `repetition_penalty`, `num_beams`).
   - Temp directory per request, cleaned up via Starlette `BackgroundTask` after `FileResponse` completes.
   - Clean HTTP 400 (unsupported extension, empty/malformed mesh, invalid parameters), HTTP 503 (model not ready / OOM recovery), and HTTP 500 JSON error responses without crashing the server.
2. Start `server.py`, verify `GET /health` and `POST /rig` (both rest-pose `.glb`, `use_transfer=true`, `attach_animation=true`, `.fbx`, and invalid-file 400 handling) using `curl`, validate output binaries, and document startup + `curl` + Python client usage.
