<h1 align="center">SkinTokens / TokenRig — NVIDIA T4 GPU FastAPI Server & Colab Deployment</h1>

<p align="center">
<a href="https://colab.research.google.com/github/msaadakram/skintoken-model-on-the-T4GPU/blob/main/SkinTokens_T4_Colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>
<a href="https://arxiv.org/abs/2602.04805"><img src="https://img.shields.io/badge/arXiv-2602.04805-b31b1b.svg?logo=arxiv" alt="arXiv"></a>
<a href="https://huggingface.co/VAST-AI/SkinTokens"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-blue" alt="HuggingFace Checkpoints"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License"></a>
</p>

<p align="center">
  <img src="assets/skintokens-teaser.png" width="100%" alt="TokenRig automated 3D rigging with SkinTokens"/>
</p>

Production-ready **NVIDIA T4 (16 GB VRAM, Turing `sm_75`)** adaptation of [VAST-AI-Research/SkinTokens](https://github.com/VAST-AI-Research/SkinTokens) (**TokenRig**), packaged with a FastAPI auto-rigging API (`server.py`), an isolated headless Blender worker (`bpy_worker.py`), API key authentication, ngrok public HTTPS tunneling, and a one-click Google Colab notebook ([SkinTokens_T4_Colab.ipynb](SkinTokens_T4_Colab.ipynb)).

---

## Key Features & T4 Optimizations

- **Full Turing (`sm_75`) Compatibility (No `bfloat16` / No `flash-attn` v2)**:
  - Automatically uses **`torch.float16`** and **PyTorch Memory-Efficient SDPA** on pre-Ampere GPUs (`sm < 8.0`), while keeping `bfloat16` / FlashAttention support on Ampere+ GPUs.
  - Enabled memory-efficient SDPA in Michelangelo and SkinTokens VAE transformer blocks (fixing upstream `enable_mem_efficient=False` which forced O(N²) math attention on T4).
- **Low Memory Footprint (~2.0–4.4 GiB Peak VRAM on 16 GB T4, ~3 GB RAM on 12 GB Colab)**:
  - Loads TokenRig + SkinTokens FSQ-CVAE once at startup in FP16 with `model.eval()` and `torch.inference_mode()`.
  - Frees checkpoint dictionaries immediately after `load_state_dict` so 12 GB Colab RAM never holds duplicate weights.
  - Serializes inference via an `asyncio.Lock` single-worker queue and runs `gc.collect()` + `torch.cuda.empty_cache()` after every request.
- **High-Speed GPU & Blender Pipeline**:
  - **GPU-vectorized `VocabSwitchingLogitsProcessor`**: precomputed GPU state mask table with a single batched sync per decoding step (bit-for-bit equivalent to upstream FSM).
  - **Precomputed VAE decode queries + batched 4-bone decoding**: computes 54,000-point Fourier positional embeddings & query projections once across all bones instead of repeating per bone.
  - **Vectorized Blender C++ mesh I/O**: uses `calc_loop_triangles()` + `foreach_get` in `extract_mesh()`, caches the imported Blender scene in `bpy_worker.py` to avoid reloading on `use_transfer=true`, and uses `argpartition` + batched vertex-group writes in `make_asset()`.
  - **Connected Head-to-Tail Skeleton Export**: fixed an upstream duplicate `sons[p].append(i)` bug in [src/rig_package/parser/bpy.py](src/rig_package/parser/bpy.py) so all single-child bone beams link ball-to-ball (`0.0000` gap, `use_connect=True`) with properly oriented local axes instead of floating disconnected stubs.
  - **Crash-isolated headless `bpy` worker ([bpy_worker.py](bpy_worker.py))**: runs Blender 4.5 in a lightweight spawned subprocess without PyTorch/CUDA, eliminating `bpy`+CUDA exit deadlocks and preventing malformed meshes from crashing the GPU server.
- **Production API & Deployment**:
  - FastAPI endpoints: `GET /health` and `POST /rig` (returns rigged `.glb`, `.gltf`, or `.fbx` directly as `FileResponse`, with automatic temp-file cleanup).
  - Optional **API Key Authentication** (`SKINTOKENS_API_KEY` via `X-API-Key` or `Authorization: Bearer`) and CORS support.
  - Optional **looping procedural idle/rig-test animation** (`attach_animation=true`) exported directly into `.glb` / `.fbx`.
  - Ready-to-run **Google Colab + ngrok** notebook ([SkinTokens_T4_Colab.ipynb](SkinTokens_T4_Colab.ipynb)).

---

## Verified Benchmarks (NVIDIA Tesla T4 16 GB / Google Colab 2 vCPU, 12 GB RAM)

| Test Mesh | Geometry | Settings | GPU Inference | Total End-to-End | Peak VRAM | Result |
| --- | --- | --- | --- | --- | --- | --- |
| `examples/giraffe.glb` | 14,807 verts / 21,636 tris | `num_beams=10`, `use_transfer=true`, GLB | `39.86 s` | `43.45 s` | `2.31 GiB` | 47 joints, 2 textures, 100% verts weighted |
| `examples/giraffe.glb` | 14,807 verts / 21,636 tris | `num_beams=4`, `attach_animation=true`, GLB | `25.72 s` | `29.27 s` | `1.97 GiB` | 48 joints, 1 animation (144 channels) |
| `examples/giraffe.glb` | 14,807 verts / 21,636 tris | `num_beams=1`, `output_format=fbx` | `13.30 s` | `16.33 s` | `1.97 GiB` | 29 joints, valid binary FBX |
| High-poly humanoid `.glb` *(before speedups)* | 351,837 verts / 494,676 tris | `num_beams=10`, `use_transfer=true`, GLB | `22.54 s` | `66.89 s` | `2.26 GiB` | 28 joints, 2 textures |
| High-poly humanoid `.glb` *(optimized, connected bones)* | 351,837 verts / 494,676 tris | `num_beams=10`, `do_sample=false`, `use_transfer=true`, GLB | **`17.93–22.36 s`** | **`34.96–37.86 s`** | `4.28 GiB` | **22–28 connected joints (`0.0000` chain gap), `98.8–99.0/100 (A+)`**, 2 textures |

- **Startup model load (one-time)**: ~35–38 s (`1.09 GiB` steady-state VRAM, ~2.1 GB RSS).

---

## Quick Start 1: Google Colab (T4 GPU) + ngrok Public Endpoint

Click the badge below to launch in Google Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/msaadakram/skintoken-model-on-the-T4GPU/blob/main/SkinTokens_T4_Colab.ipynb)

### Step-by-Step Colab & ngrok Setup
1. In Google Colab, select **Runtime -> Change runtime type -> T4 GPU**.
2. Get a free ngrok authtoken at [dashboard.ngrok.com/get-started/your-authtoken](https://dashboard.ngrok.com/get-started/your-authtoken).
3. In Colab's left sidebar, click the **Secrets (key icon)** tab and add:
   - `NGROK_AUTHTOKEN` = your ngrok authtoken
   - `SKINTOKENS_API_KEY` *(optional)* = your chosen secret API key (e.g., `sk_rig_my_secret_123`). If omitted and `AUTO_GENERATE_API_KEY` is enabled, the notebook generates a strong random key automatically.
4. Run all cells top-to-bottom:
   - Clones this repo, creates Python 3.11 `.venv` with `uv`, installs PyTorch CUDA 12.8 + `requirements_t4.txt` (including `bpy 4.5` and `pyngrok`), downloads pretrained checkpoints from `VAST-AI/SkinTokens`, starts `server.py`, opens the ngrok HTTPS tunnel, and prints your live public URL + ready-to-use `curl` command.
   - Cell 7 runs an automatic end-to-end verification test (`GET /health`, `401` unauthorized check, and `POST /rig` on `examples/giraffe.glb`).

---

## Quick Start 2: Local / Linux Server (NVIDIA T4 or Newer GPU)

### 1. Clone & Create Python 3.11 Virtual Environment
```bash
git clone https://github.com/msaadakram/skintoken-model-on-the-T4GPU.git SkinTokens
cd SkinTokens

# Install uv if not installed
pip install uv

# Create isolated Python 3.11 environment (required for bpy 4.x wheels)
uv venv --python 3.11 .venv

# Install PyTorch CUDA 12.8 (supports T4 sm_75 through Blackwell sm_120)
uv pip install --python .venv/bin/python \
  torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
  --index-url https://download.pytorch.org/whl/cu128

# Install T4-verified dependencies (no flash-attn required)
uv pip install --python .venv/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  "torch==2.7.0+cu128" "torchvision==0.22.0+cu128" "torchaudio==2.7.0+cu128" \
  -r requirements_t4.txt
```

### 2. Download Pretrained Checkpoints
```bash
.venv/bin/python download.py --model
```
This downloads from Hugging Face (`VAST-AI/SkinTokens` and `Qwen/Qwen3-0.6B`):
- `experiments/skin_vae_2_10_32768/last.ckpt` (~465 MB)
- `experiments/articulation_xl_quantization_256_token_4/grpo_1400.ckpt` (~1.08 GB)
- `models/Qwen3-0.6B/` (config & tokenizer files only)

### 3. Start the FastAPI Server
```bash
# Option A: Open local server (no API key)
.venv/bin/python -m uvicorn server:app --host 0.0.0.0 --port 8000 --workers 1

# Option B: Protected server with API key authentication (recommended when using ngrok)
export SKINTOKENS_API_KEY="sk_rig_your_secret_api_key_here"
.venv/bin/python -m uvicorn server:app --host 0.0.0.0 --port 8000 --workers 1
```

#### Optional Environment Variables
| Variable | Default | Description |
| --- | --- | --- |
| `SKINTOKENS_API_KEY` | *(empty — disabled)* | When set, protects `POST /rig` via `X-API-Key` or `Authorization: Bearer` header |
| `SKINTOKENS_CKPT` | `experiments/articulation_xl_quantization_256_token_4/grpo_1400.ckpt` | Path to TokenRig checkpoint |
| `SKINTOKENS_MAX_UPLOAD_MB` | `100` | Maximum uploaded mesh size in MB |
| `SKINTOKENS_DTYPE` | *(auto: `float16` on T4, `bfloat16` on Ampere+)* | Override compute dtype (`float16`, `bfloat16`, `float32`) |
| `SKINTOKENS_ATTN` | *(auto: `sdpa` on T4)* | Override LLM attention backend (`sdpa`, `eager`, `flash_attention_2`) |

#### Expose Locally with ngrok (CLI or Python)
```bash
# Authenticate once
ngrok config add-authtoken <YOUR_NGROK_AUTHTOKEN>

# Start HTTPS tunnel to port 8000
ngrok http 8000
```

---

## API Reference & Authentication Guide

Interactive Swagger documentation is available at `<BASE_URL>/docs` (use the **Authorize** button in Swagger UI to enter your `X-API-Key` when auth is enabled).

### Authentication (`SKINTOKENS_API_KEY`)
When `SKINTOKENS_API_KEY` is configured on the server:
- `GET /health` remains **public** (reports `"auth_enabled": true`).
- `POST /rig` **requires** your key in **either** header:
  - `X-API-Key: <YOUR_API_KEY>` *(recommended)*
  - `Authorization: Bearer <YOUR_API_KEY>`
- Missing or wrong keys return **HTTP `401 Unauthorized`**:
  ```json
  {
    "detail": "Invalid or missing API key. Provide header 'X-API-Key: <key>' or 'Authorization: Bearer <key>'."
  }
  ```
- **ngrok Free Tier Note**: Always include header `ngrok-skip-browser-warning: true` in automated API calls to bypass ngrok's interstitial HTML page.

---

### `GET /health`
Returns server readiness, authentication status, GPU availability, headless Blender worker health, and live VRAM/RAM usage.

```bash
curl -s \
  -H "ngrok-skip-browser-warning: true" \
  "https://<YOUR_NGROK_URL>/health" | python3 -m json.tool
```

Example response (`200 OK`):
```json
{
  "status": "ok",
  "auth_enabled": true,
  "gpu_available": true,
  "model_loaded": true,
  "model_checkpoint": "experiments/articulation_xl_quantization_256_token_4/grpo_1400.ckpt",
  "compute_dtype": "torch.float16",
  "bpy_worker_alive": true,
  "bpy_version": "4.5.18 LTS",
  "gpu_busy": false,
  "load_time_seconds": 35.12,
  "jobs_completed": 3,
  "load_error": null,
  "ram": {
    "process_rss_mb": 2099.4,
    "system_used_mb": 3408.6,
    "system_available_mb": 9566.9,
    "system_total_mb": 12975.5,
    "system_percent": 26.3
  },
  "vram": {
    "device_name": "Tesla T4",
    "compute_capability": "7.5",
    "allocated_mb": 1116.8,
    "reserved_mb": 1130.0,
    "peak_allocated_mb": 2368.5,
    "free_mb": 13677.8,
    "total_mb": 14912.7
  }
}
```

---

### `POST /rig`
Accepts a 3D mesh via `multipart/form-data`, predicts its skeleton and per-vertex skinning weights on GPU, and returns the rigged (and optionally animated) 3D file directly as a downloadable binary response.

#### Form Parameters
| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `file` | file *(required)* | — | Input 3D model (`.glb`, `.gltf`, `.fbx`, `.obj`, `.dae`, `.blend`) |
| `output_format` | string | `"glb"` | Output format: `"glb"` (recommended), `"gltf"`, or `"fbx"` |
| `use_transfer` | bool | `true` | Preserve original mesh textures, PBR materials, UVs, and world scale |
| `attach_animation` | bool | `false` | Attach a looping 60-frame procedural idle/rig-test animation (`IdleTest`) |
| `skeleton_class` | string | `"articulation"` | Skeleton class conditioning: `"articulation"` (recommended), `"vroid"`, `"rignet"`, or `"auto"` |
| `do_sample` | bool | `true` | `true` = beam sampling (repo default, reliable at any `num_beams`); `false` = deterministic beam search (recommended with `num_beams=10`) |
| `num_beams` | int (1–20) | `10` | Beam search width (`10` = highest rig quality, `4` = balanced, `1` = fastest) |
| `use_postprocess` | bool | `false` | Apply voxel-based skin postprocessing |
| `use_skeleton` | bool | `false` | Keep existing skeleton from the input file and predict skinning weights only |
| `group_per_vertex` | int (1–16) | `4` | Max bone weight influences per vertex (`4` = glTF / Unity / Unreal standard) |
| `top_k` | int (1–200) | `5` | Top-k sampling (used when `do_sample=true`) |
| `top_p` | float (0–1] | `0.95` | Nucleus sampling (used when `do_sample=true`) |
| `temperature` | float (0–2] | `1.0` | Sampling temperature (used when `do_sample=true`) |
| `repetition_penalty` | float (0.5–5] | `2.0` | Autoregressive repetition penalty |

#### Response Headers (on `200 OK`)
| Header | Example | Description |
| --- | --- | --- |
| `Content-Disposition` | `attachment; filename="model_rigged.glb"` | Suggested download filename |
| `X-Rig-Joints` | `22` | Number of generated skeleton bones |
| `X-Rig-Inference-Seconds` | `17.93` | GPU inference duration (seconds) |
| `X-Rig-Total-Seconds` | `34.96` | End-to-end request duration (seconds) |
| `X-Rig-Peak-VRAM-MB` | `4381.6` | Peak GPU VRAM used for this job (MiB) |
| `X-Rig-Animated` | `false` | Whether an idle test animation was attached |
| `X-Rig-Format` | `glb` | Exported 3D format |

#### Error Responses
| HTTP Status | Meaning |
| --- | --- |
| `400 Bad Request` | Unsupported input/output format, empty file, file too large, or malformed/truncated 3D mesh |
| `401 Unauthorized` | Missing or invalid `X-API-Key` / `Authorization: Bearer` header (when `SKINTOKENS_API_KEY` is set) |
| `500 Internal Server Error` | CUDA OOM or unexpected Blender/inference failure (server recovers cleanly without crashing) |
| `503 Service Unavailable` | Model failed to load or is still initializing |

---

## How to Call the API (Client Examples)

Replace `API_URL` with your ngrok URL (e.g., `https://xxxx.ngrok-free.app`) or `http://127.0.0.1:8000`, and `API_KEY` with your `SKINTOKENS_API_KEY`.

### 1. `cURL` (Using `X-API-Key`)
```bash
export API_URL="https://xxxx.ngrok-free.app"
export API_KEY="sk_rig_your_secret_api_key_here"

curl -f -D - -o model_rigged.glb \
  -X POST "${API_URL}/rig" \
  -H "ngrok-skip-browser-warning: true" \
  -H "X-API-Key: ${API_KEY}" \
  -F "file=@model.glb" \
  -F "output_format=glb" \
  -F "use_transfer=true" \
  -F "attach_animation=false" \
  -F "do_sample=true" \
  -F "num_beams=10"
```

Using `Authorization: Bearer` instead of `X-API-Key` (also supported):
```bash
curl -f -o model_animated.glb \
  -X POST "${API_URL}/rig" \
  -H "ngrok-skip-browser-warning: true" \
  -H "Authorization: Bearer ${API_KEY}" \
  -F "file=@model.glb" \
  -F "output_format=glb" \
  -F "use_transfer=true" \
  -F "attach_animation=true" \
  -F "num_beams=4"
```

### 2. Python (`requests`)
```python
import requests

API_URL = "https://xxxx.ngrok-free.app"  # or "http://127.0.0.1:8000"
API_KEY = "sk_rig_your_secret_api_key_here"  # set to "" if auth is disabled

headers = {"ngrok-skip-browser-warning": "true"}
if API_KEY:
    headers["X-API-Key"] = API_KEY

# 1. Check server health
health = requests.get(f"{API_URL}/health", headers=headers, timeout=15).json()
print("Server health:", health["status"], "| VRAM free MB:", health["vram"]["free_mb"])

# 2. Upload 3D mesh and save rigged GLB
input_file = "model.glb"
output_file = "model_rigged.glb"

with open(input_file, "rb") as f:
    resp = requests.post(
        f"{API_URL}/rig",
        headers=headers,
        files={"file": ("model.glb", f, "model/gltf-binary")},
        data={
            "output_format": "glb",       # "glb", "gltf", or "fbx"
            "use_transfer": "true",       # preserve textures & scale
            "attach_animation": "false",  # "true" to attach looping idle test animation
            "do_sample": "true",          # "false" with num_beams=10 for deterministic beam search
            "num_beams": "10",            # 1-4 faster, 10 highest quality
        },
        timeout=600,
    )

resp.raise_for_status()
with open(output_file, "wb") as out:
    out.write(resp.content)

print(
    f"Saved {output_file} ({len(resp.content) / 1024**2:.2f} MB) | "
    f"joints={resp.headers.get('X-Rig-Joints')} | "
    f"infer={resp.headers.get('X-Rig-Inference-Seconds')}s | "
    f"total={resp.headers.get('X-Rig-Total-Seconds')}s"
)
```

### 3. JavaScript / Node.js (`fetch`)
```javascript
import fs from "node:fs";

const API_URL = "https://xxxx.ngrok-free.app";
const API_KEY = "sk_rig_your_secret_api_key_here";

const form = new FormData();
const blob = new Blob([fs.readFileSync("model.glb")], { type: "model/gltf-binary" });
form.append("file", blob, "model.glb");
form.append("output_format", "glb");
form.append("use_transfer", "true");
form.append("attach_animation", "false");
form.append("do_sample", "true");
form.append("num_beams", "10");

const res = await fetch(`${API_URL}/rig`, {
  method: "POST",
  headers: {
    "ngrok-skip-browser-warning": "true",
    "X-API-Key": API_KEY,
  },
  body: form,
});

if (!res.ok) {
  throw new Error(`HTTP ${res.status}: ${await res.text()}`);
}

const buffer = Buffer.from(await res.arrayBuffer());
fs.writeFileSync("model_rigged.glb", buffer);
console.log("Saved model_rigged.glb | joints:", res.headers.get("X-Rig-Joints"));
```

---

## Rig Quality Analysis (`analyze_rig.py`)

After rigging any `.glb` file, you can quantitatively score its skeleton and skinning quality using the included analyzer:

```bash
.venv/bin/python analyze_rig.py model_rigged.glb
```

It inspects the exported glTF binary directly and reports:
- **Skeleton integrity**: single root, bone count, zero-NaN check, minimum bone length (% of bounding-box diagonal), and % of joints contained inside the mesh bounding box
- **Bilateral symmetry error**: average mirror distance across the mesh X-center (% of diagonal; `< 1.0%` indicates crisp left/right symmetry)
- **Skinning weight integrity**: % of vertices normalized to `sum = 1.0`, orphan (unweighted) vertex count, average & max bone influences per vertex (`<= 4` standard for glTF / Unity / Unreal), and active bone coverage
- **Spatial smoothness**: average edge-wise L1 weight difference across connected mesh triangles (low = smooth joint bending without seam tearing)
- **Overall score (0–100) & grade** (e.g. `A+ (Production Ready)`)

---

## Repository Structure

```text
.
├── SkinTokens_T4_Colab.ipynb   # One-click Google Colab T4 setup + FastAPI + ngrok notebook
├── server.py                   # Production FastAPI server (GPU lock, auth, CORS, cleanup)
├── bpy_worker.py               # Crash-isolated headless Blender 4.5 worker (no torch/CUDA)
├── analyze_rig.py              # Quantitative rig quality analyzer for rigged .glb files
├── requirements_t4.txt         # Pinned Python 3.11 + T4-compatible dependencies
├── PLAN.md                     # Full T4 architecture analysis & memory/precision plan
├── download.py                 # Downloads pretrained SkinTokens + Qwen3-0.6B config
├── demo.py                     # Original upstream CLI / Gradio script
├── examples/giraffe.glb        # Sample 3D mesh for testing
├── configs/skeleton/           # Skeleton part configs (mixamo, vroid)
└── src/                        # TokenRig, SkinTokens FSQ-CVAE, Michelangelo & Blender parser (T4-patched)
```

---

## Upstream Acknowledgements & Citation

Based on [VAST-AI-Research/SkinTokens](https://github.com/VAST-AI-Research/SkinTokens) (MIT License).

```bibtex
@article{zhang2026skintokens,
  title   = {SkinTokens: A Learned Compact Representation for Unified Autoregressive Rigging},
  author  = {Zhang, Jia-Peng and Pu, Cheng-Feng and Guo, Meng-Hao and Cao, Yan-Pei and Hu, Shi-Min},
  journal = {arXiv preprint arXiv:2602.04805},
  year    = {2026}
}
```
