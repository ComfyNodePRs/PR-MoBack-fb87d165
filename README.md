<div align="center">

<img src="assets/MoBack-horizontal.webp" alt="MoBack" width="460">

<h3>End-to-End Video Background Replacement with Versatile Guidance</h3>

<p>
  <a href="https://orange-3dv-team.github.io/MoBack/"><img src="https://img.shields.io/badge/Project%20Page-MoBack-2C78FF?style=flat-square" alt="Project Page"></a>
  <img src="https://img.shields.io/badge/arXiv-Coming%20Soon-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv Coming Soon">
  <a href="https://huggingface.co/ShaoDingBao/MoBack-Turbo"><img src="https://img.shields.io/badge/Hugging%20Face-MoBack--Turbo-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face: MoBack-Turbo"></a>
  <a href="https://www.modelscope.cn/models/lalaalla/MoBack-Turbo"><img src="https://img.shields.io/badge/ModelScope-MoBack--Turbo-624AFF?style=flat-square&logo=modelscope&logoColor=white" alt="ModelScope: MoBack-Turbo"></a>
  <a href="comfyui/README.md"><img src="https://img.shields.io/badge/ComfyUI-Supported-2C78FF?style=flat-square" alt="ComfyUI Supported"></a>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.12+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.12+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-FF8000?style=flat-square" alt="License: Apache 2.0"></a>
</p>

<p>
  <a href="#news">News</a> •
  <a href="#overview">Overview</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#agent-assisted-setup">Agent Setup</a> •
  <a href="#installation">Installation</a> •
  <a href="#model-weights">Model Weights</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#stage-1-t2v-inference">Stage-1 T2V</a> •
  <a href="#memory-optimization">Memory Optimization</a> •
  <a href="#comfyui-integration">ComfyUI</a> •
  <a href="#keyframe-editing-task-c">Keyframe Editing</a> •
  <a href="#citation">Citation</a>
</p>

<br>

<img src="assets/teaser.webp" alt="MoBack Tasks A, B, and C Overview" width="100%">

</div>

---

## News

- **[2026-12]** Released the **MoBack-Turbo** weights and the **Stage-1 Vision-based KD T2V conditioner** (`stage1_t2v/`, VBench **82.61**) on [Hugging Face](https://huggingface.co/ShaoDingBao/MoBack-Turbo) and [ModelScope](https://www.modelscope.cn/models/lalaalla/MoBack-Turbo), along with the standalone T2V inference pipeline (`infer_t2v.py`).
- **[2026-11]** Released the **MoBack-Turbo** inference codebase, custom Triton kernels (VSA, RoPE, modulation, VAE padding), low-VRAM offloading modes, and native ComfyUI nodes.

### Release Checklist

- [x] **Project Page** — Interactive gallery and benchmark comparisons at [orange-3dv-team.github.io/MoBack](https://orange-3dv-team.github.io/MoBack/).
- [x] **Inference Code & ComfyUI Integration** — Standalone CLI, custom Triton kernels, multi-tier VRAM offloading, Task C keyframe helper, and native ComfyUI workflows.
- [x] **MoBack-Turbo Weights** — Distilled MoBack-Turbo experts, query conditioner weights, and paired Turbo LoRA adapters on [Hugging Face](https://huggingface.co/ShaoDingBao/MoBack-Turbo) and [ModelScope](https://www.modelscope.cn/models/lalaalla/MoBack-Turbo).
- [x] **Stage-1 Aligned MLLM–DiT Checkpoint & T2V Pipeline** — Vision-based KD `Qwen3-VL` LoRA + learnable queries/connector (`stage1_t2v/` on [Hugging Face](https://huggingface.co/ShaoDingBao/MoBack-Turbo/tree/main/stage1_t2v) & [ModelScope](https://www.modelscope.cn/models/lalaalla/MoBack-Turbo/files)) and standalone `infer_t2v.py` pipeline for native `Wan2.2-T2V-A14B`.
- [ ] **Technical Report** — Release the arXiv paper for *MoBack: End-to-End Video Background Replacement with Versatile Guidance*.

---

## Overview

**MoBack** is a unified, end-to-end video background replacement framework that synthesizes new dynamic backgrounds and harmonizes foreground lighting while faithfully preserving subject identity and motion—without external matting, segmentation masks, or multi-stage compositing.

This repository provides **MoBack-Turbo**, the fast **4-step deterministic distilled inference** engine for MoBack. A single model supports **three complementary guidance modes**:

| Task | Guidance Mode | Required Inputs | Best Suited For |
| :---: | :--- | :--- | :--- |
| **A** | **Text-Guided Replacement** | Source video + text instruction | Creative scene changes and relighting from text alone |
| **B** | **Background Reference** | Source video + instruction + `1–3` background images & anchors | Placing the subject into a specific target environment |
| **C** | **Keyframe Propagation** | Source video + instruction + `1–3` edited full frames & anchors | Fine-grained spatial control propagated cleanly across time |

### Key Highlights

- **Unified In-Context Conditioning:** Conditions directly on source video, text instructions, background plates, and edited keyframes via frame-axis latent concatenation.
- **MLLM-to-DiT Alignment (`Qwen3-VL` → `Wan` DiT):** Bridges **Qwen3-VL-8B-Instruct** to the video DiT through learnable query tokens, a zero-centered RMSNorm + MLP connector, and language-branch LoRA adapters, aligned via multi-task pre-training (T2V, T2I, reconstruction) and knowledge distillation from `umT5`.
- **Fine-Grained Reference Control:** Adds two learnable embeddings to reference tokens—a **Reference Type Embedding** ($E_r$, distinguishing background plates from edited keyframes) and a **Subframe Anchor Embedding** ($E_s$, encoding exact pixel-frame timing within temporally compressed VAE groups).
- **4-Step Distilled Inference (`MoBack-Turbo`):** Combines **Video Sparse Attention (VSA)**, phased distillation across high-noise and low-noise Wan experts (`2 + 2` steps, `guidance = 1`, no CFG overhead), and custom **Triton kernels** verified for numerical parity against the BF16 eager baseline.
- **Curated Data & Benchmark:** Trained on **MoBack-100K** (**105,191** curated source–target video pairs) and evaluated on **MoBack-Bench** (**150** held-out pairs).

---

## Architecture

<p align="center">
  <img src="assets/moback_method.webp" alt="MoBack Architecture" width="100%">
</p>

1. **Stage 1 — MLLM–DiT Alignment:** Trains `Qwen3-VL` LoRA adapters, learnable queries, and the two-layer MLP connector across T2V, T2I, and visual reconstruction tasks, followed by velocity-matching distillation from `umT5`.
2. **Stage 2 — Video Background Replacement:** Concatenates reference, target, and source latents along the temporal axis with frame-aligned 3D RoPE, injects $E_r$ and $E_s$ on reference tokens, and jointly adapts DiT self-attention and the MLLM conditioning branch.
3. **Turbo Acceleration:** Applies 4×4×4 segment-aware Video Sparse Attention (VSA) and phased distribution-matching distillation across dual high-noise / low-noise experts, accelerated by custom Triton kernels.

---

## Agent-Assisted Setup

Prefer letting an AI coding agent (**Claude Code**, **Codex**, **Antigravity**, **Cursor**, **Gemini CLI**, **Windsurf**, etc.) deploy the repository for you? This repo ships with a machine-actionable playbook ([`AGENTS.md`](AGENTS.md) / [`CLAUDE.md`](CLAUDE.md)) and a zero-dependency hardware/weight checker ([`scripts/check_env.py`](scripts/check_env.py)).

Paste one sentence into your coding agent:

```text
Clone https://github.com/Orange-3DV-Team/MoBack (or use this checkout), read AGENTS.md, run python3 scripts/check_env.py --weights weights --check-mirrors --json, install the matching CUDA PyTorch environment, download the required weights from the fastest reachable hub (Hugging Face / HF-Mirror / ModelScope), pick the right VRAM flags for my GPU, and run a verification smoke test.
```

<details>
<summary><b>中文一句话部署提示词（可直接复制给 AI Agent）</b></summary>

```text
克隆 https://github.com/Orange-3DV-Team/MoBack（或直接使用当前目录），阅读 AGENTS.md 并运行 python3 scripts/check_env.py --weights weights --check-mirrors --json，按本机 GPU 显存和 CUDA 版本自动配置 .venv 环境，自动选择最快的镜像源（ModelScope / HF-Mirror / Hugging Face）下载所需权重，匹配合适的显存优化参数并跑通冒烟测试。
```

</details>

---

## Installation

> [!NOTE]
> **System Requirements:** Linux with a CUDA-enabled, BF16-capable GPU and Triton.
> The reference environment runs **Python 3.10.13** and **PyTorch 2.12.1 (CUDA 13.0)** on an **NVIDIA RTX PRO 6000 Blackwell** GPU.

1. **Clone the repository, create a clean Python 3.10+ environment, and install the CUDA build of PyTorch and `torchvision`** (which includes the matching Triton runtime on Linux) for your CUDA version. See [pytorch.org](https://pytorch.org/get-started/locally/) for the exact index URL for your system:

```bash
git clone https://github.com/Orange-3DV-Team/MoBack.git
cd MoBack

python -m venv .venv
source .venv/bin/activate

# Example: replace cu130 with the CUDA build matching your driver
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

2. **Install the remaining Python dependencies and verify the CLI:**

```bash
python -m pip install -r requirements.txt
python infer.py --help
```

---

## Model Weights

MoBack-Turbo requires local paths to four components:

| CLI&nbsp;Flag | Component | Hugging&nbsp;Face | ModelScope | Expected Contents |
| :--- | :--- | :---: | :---: | :--- |
| <code>-&#8288;-&#8288;model</code> | **MoBack-Turbo bundle** | [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/ShaoDingBao/MoBack-Turbo) | [![ModelScope](https://img.shields.io/badge/ModelScope-624AFF?style=flat-square&logo=modelscope&logoColor=white)](https://www.modelscope.cn/models/lalaalla/MoBack-Turbo) | `high_noise_model/`, `low_noise_model/`, `query_contract.json`, `query_ema.safetensors` |
| <code>-&#8288;-&#8288;lora</code> | **Paired Turbo LoRAs** | [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/ShaoDingBao/MoBack-Turbo/tree/main/adapters) | [![ModelScope](https://img.shields.io/badge/ModelScope-624AFF?style=flat-square&logo=modelscope&logoColor=white)](https://www.modelscope.cn/models/lalaalla/MoBack-Turbo/files) | `adapters/high_noise_model.safetensors`, `adapters/low_noise_model.safetensors` *(in bundle)* |
| <code>-&#8288;-&#8288;conditioner</code> | **Stage-1 KD T2V conditioner** | [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/ShaoDingBao/MoBack-Turbo/tree/main/stage1_t2v) | [![ModelScope](https://img.shields.io/badge/ModelScope-624AFF?style=flat-square&logo=modelscope&logoColor=white)](https://www.modelscope.cn/models/lalaalla/MoBack-Turbo/files) | `stage1_t2v/query_conditioner.safetensors` (`845 MB`), `query_contract.json` *(in bundle)* |
| <code>-&#8288;-&#8288;qwen</code> | **Qwen3-VL-8B-Instruct** | [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | [![ModelScope](https://img.shields.io/badge/ModelScope-624AFF?style=flat-square&logo=modelscope&logoColor=white)](https://www.modelscope.cn/models/Qwen/Qwen3-VL-8B-Instruct) | Complete local directory (weights, tokenizer, video processor, chat template) |
| <code>-&#8288;-&#8288;vae</code>&nbsp;/&nbsp;<code>-&#8288;-&#8288;wan</code> | **Wan2.2-T2V-A14B & VAE** | [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B) | [![ModelScope](https://img.shields.io/badge/ModelScope-624AFF?style=flat-square&logo=modelscope&logoColor=white)](https://www.modelscope.cn/models/Wan-AI/Wan2.2-T2V-A14B) | `Wan2.1_VAE.pth` (plus `high_noise_model/` & `low_noise_model/` for Stage-1 T2V) |

```bash
# Option 1: Download from Hugging Face (full bundle: MoBack-Turbo + adapters/ + stage1_t2v/)
hf download ShaoDingBao/MoBack-Turbo --local-dir weights/MoBack-Turbo
# Or download only the 845 MB Stage-1 KD T2V conditioner:
hf download ShaoDingBao/MoBack-Turbo --include "stage1_t2v/*" --local-dir weights/MoBack-Turbo

# Option 2: Download from ModelScope
pip install modelscope
modelscope download --model lalaalla/MoBack-Turbo --local_dir weights/MoBack-Turbo
```

<details>
<summary><b>Expected directory layout &amp; numerical precision protocol</b></summary>

```text
weights/
├── MoBack-Turbo/                 # --model
│   ├── high_noise_model/         # config.json + Diffusers safetensors
│   ├── low_noise_model/          # config.json + Diffusers safetensors
│   ├── query_contract.json
│   ├── query_ema.safetensors
│   ├── adapters/                 # --lora
│   │   ├── high_noise_model.safetensors
│   │   └── low_noise_model.safetensors
│   └── stage1_t2v/               # --conditioner (for infer_t2v.py)
│       ├── query_contract.json
│       └── query_conditioner.safetensors
├── Qwen3-VL-8B-Instruct/         # --qwen
├── Wan2.2-T2V-A14B/              # --wan (Stage-1 T2V native experts + Wan2.1_VAE.pth)
└── Wan2.1_VAE.pth                # --vae
```

- Paired DiT LoRAs are merged in **FP32** at strength `1.0` before sampling.
- Sampling runs deterministically in **4 steps** (`LightX2VFourStep`, `shift = 5`, `guidance = 1`): steps `1–2` on the high-noise expert and steps `3–4` on the low-noise expert, loaded sequentially onto a single GPU.
- Model weights execute in **BF16** while initial noise and flow updates remain in **FP32**.

</details>

---

## Quick Start

### 1. Prepare a Job Manifest (`jobs.jsonl`)

Copy [`examples/jobs.jsonl`](examples/jobs.jsonl) and specify one JSON job object per line. Relative media paths resolve from your working directory, and all frame indices are **zero-based**:

```jsonl
{"id": "task_a", "task": "A", "source_video": "/path/to/source.mp4", "prompt": "Replace the background with a sunlit garden.", "num_frames": 49}
{"id": "task_b", "task": "B", "source_video": "/path/to/source.mp4", "prompt": "Replace the background using Picture 1. Preserve the subject and motion.", "reference_images": ["/path/to/background.png"], "anchor_frame_indices": [0], "num_frames": 49}
{"id": "task_c", "task": "C", "source_video": "/path/to/source.mp4", "prompt": "Propagate the edit from Picture 1 at frame 24, preserving motion.", "reference_images": ["/path/to/edited_frame.png"], "anchor_frame_indices": [24], "num_frames": 49}
```

### 2. Run Batch Inference

```bash
CUDA_VISIBLE_DEVICES=0 python infer.py \
  --model weights/MoBack-Turbo \
  --lora weights/MoBack-Turbo/adapters \
  --qwen weights/Qwen3-VL-8B-Instruct \
  --vae weights/Wan2.1_VAE.pth \
  --manifest examples/jobs.jsonl \
  --output results
```

Each job writes a silent `<output>/<id>.mp4` at `source_fps / frame_stride` using atomic file replacement. Existing outputs with the same `id` are rejected to avoid accidental overwrites—specify a fresh `--output` directory when rerunning.

<details>
<summary><b>Job manifest schema &amp; resolution modes</b></summary>

| Field | Default | Description |
| :--- | :--- | :--- |
| `id` | *(required)* | Unique output filename stem (`<id>.mp4`; no path separators) |
| `task` | *(required)* | Guidance mode: `"A"`, `"B"`, or `"C"` |
| `source_video` | *(required)* | Path to source video |
| `prompt` | *(required)* | Editing instruction |
| `reference_images` | `[]` | `1–3` image paths for Tasks B & C; each must match the source video's native dimensions |
| `anchor_frame_indices` | `[]` | `1–3` distinct zero-based frame indices paired with `reference_images`; each must land on a sampled frame |
| `clip_start_frame` | `0` | Zero-based starting frame in the source video |
| `num_frames` | `49` | Clip length of the form `4k + 1` (e.g. `9`, `25`, `49`) that fits within the source video |
| `frame_stride` | `1` | Positive temporal sampling stride (`output_fps = source_fps / frame_stride`) |
| `seed` | `42` | Random seed for initial FP32 noise |
| `resolution_mode` | `"original"` | `"original"` (symmetric edge padding to model grid, cropped back after decode), `"max_side"`, or `"fixed"` |
| `resolution_max_side` | — | Required when `resolution_mode="max_side"` (e.g. `720`); preserves aspect ratio without upscaling |
| `height`, `width` | — | Required when `resolution_mode="fixed"`; both must be divisible by `16` |

</details>

---

<a id="lower-gpu-memory-use"></a>

## Memory Optimization

`infer.py` provides composable offloading flags to fit different GPU VRAM budgets. All modes preserve the exact same BF16 sampler and FP32 LoRA merge semantics:

| CLI Flags | Active GPU Memory Footprint | Trade-off |
| :--- | :--- | :--- |
| *(Default)* | Full `Qwen3-VL` during conditioning, then one DiT expert at a time | Fastest inference; requires highest VRAM |
| `--offload-dit` | Full `Qwen3-VL` during conditioning, then **one DiT block at a time** | Lower DiT peak VRAM; streams blocks from host RAM |
| `--low-vram` | `Qwen3-VL` vision tower + **one decoder layer** at a time, then **one DiT block at a time** *(implies `--offload-dit`)* | Significant VRAM savings across both MLLM and DiT |
| `--low-vram --offload-vae-cache` | Same as above, plus stores VAE causal convolution frame history in CPU RAM between chunks | Minimal peak VRAM (convolutions still execute on GPU) |

> [!TIP]
> - `--offload-vae-cache` can be enabled independently of `--low-vram`.
> - On tight GPU budgets, set `PYTORCH_ALLOC_CONF=expandable_segments:True` before launching Python to reduce CUDA memory fragmentation.
> - Offloaded modes increase host RAM usage and PCIe transfer overhead; the first run at a new spatial/temporal shape will also incur one-time Triton JIT compilation.

---

## ComfyUI Integration

MoBack-Turbo ships with native ComfyUI custom nodes (tested on **ComfyUI 0.23.0**) using ComfyUI's built-in `VIDEO` type:

```text
Load Video ──▶ MoBack-Turbo Video Edit ──▶ Save Video
                      ▲
      MoBack-Turbo Model Loader
```

```bash
ln -s /path/to/MoBack/comfyui /path/to/ComfyUI/custom_nodes/MoBack-Turbo
cd /path/to/ComfyUI
MOBACK_TURBO_PYTHON=/path/to/MoBack/.venv/bin/python python main.py
```

The node executes inference in an isolated worker process on ComfyUI's active CUDA GPU, automatically releases managed GPU models before sampling, reports live stage progress, and supports clean cancellation.

See **[comfyui/README.md](comfyui/README.md)** for full installation details, model directory layout, and ready-to-import workflows:
- [`comfyui/example_workflows/text_edit.json`](comfyui/example_workflows/text_edit.json) — Task A text-guided editing
- [`comfyui/example_workflows/keyframe_edit.json`](comfyui/example_workflows/keyframe_edit.json) — Task B / C reference-guided editing

---

## Keyframe Editing (Task C)

To prepare temporally consistent edited keyframes for **Task C**, [`edit_keyframes.py`](edit_keyframes.py) extracts anchor frames from your source video, calls any Gemini-compatible `generateContent` image-editing endpoint (`x-goog-api-key`), validates aspect ratios and resizes outputs back to native dimensions, and generates a ready-to-run `task_c.jsonl` manifest.

```bash
export GEMINI_BASE_URL='https://YOUR-API-HOST/v1beta'
export GEMINI_MODEL='YOUR-IMAGE-EDITING-MODEL'
read -rsp 'Gemini API key: ' GEMINI_API_KEY && export GEMINI_API_KEY

python edit_keyframes.py --config examples/keyframes.json --output results/keyframes
```

Then run `infer.py` with `--manifest results/keyframes/task_c.jsonl` and a fresh `--output` directory.

<details>
<summary><b>Keyframe configuration details (<code>examples/keyframes.json</code>)</b></summary>

- Configure `source_video`, `instruction`, `clip_start_frame`, `num_frames`, and zero-based `anchor_frame_indices` in [`examples/keyframes.json`](examples/keyframes.json).
- Match `image_config.aspectRatio` to your source video (or omit `image_config` to use model defaults).
- Each shot starts an independent conversation. Set `history` to `"full"` *(default: retains all prior turns within a shot)* or `"anchor"` *(conditions each subsequent frame on the first edited pair)*.
- Overlapping anchor frames across clips within a shot are edited once and reused; rerunning with the same config and output directory resumes cleanly from cached replies.
- See the [Gemini image generation & editing documentation](https://ai.google.dev/gemini-api/docs/image-generation) for endpoint and model details.

</details>

---

## Stage-1 T2V Inference

Use [`infer_t2v.py`](infer_t2v.py) to run pure text-to-video generation with our **Stage-1 Vision-based KD MLLM–DiT conditioner** (`stage1_t2v/`, `845 MB`: `Qwen3-VL-8B-Instruct` rank-64 LoRA + learnable queries + 2-layer MLP connector, VBench Total **82.61**) on top of the frozen native **`Wan2.2-T2V-A14B`** dual experts—no `umT5` text encoder required, and the vision tower is automatically skipped to save VRAM.

### Batch Manifest (`examples/t2v.jsonl`)

```bash
CUDA_VISIBLE_DEVICES=0 python infer_t2v.py \
  --wan weights/Wan2.2-T2V-A14B \
  --conditioner weights/MoBack-Turbo/stage1_t2v \
  --qwen weights/Qwen3-VL-8B-Instruct \
  --manifest examples/t2v.jsonl \
  --output results/t2v
```

### Single-Prompt Quick Run

```bash
CUDA_VISIBLE_DEVICES=0 python infer_t2v.py \
  --wan weights/Wan2.2-T2V-A14B \
  --conditioner weights/MoBack-Turbo/stage1_t2v \
  --qwen weights/Qwen3-VL-8B-Instruct \
  --prompt "A cute corgi running along a sunlit sandy beach as gentle ocean waves roll onto the shore." \
  --id corgi --height 512 --width 512 --num-frames 49 --seed 2027 \
  --output results/t2v
```

- **Default VBench protocol:** `--sampler unipc --steps 20 --shift 12.0 --guidance-scale 5.0 --boundary 0.875 --fps 16`. Switch to `--sampler euler` (e.g., `--steps 50`) if you prefer FlowMatch Euler.
- **Optional 4-step Lightning T2V:** Pass `--lora /path/to/Wan2.2-Lightning-LoRA` (containing paired high/low noise LoRA safetensors) to automatically switch to `--sampler lightx2v --steps 4 --shift 5.0 --guidance-scale 1.0`.
- **Memory optimization:** Supports the same `--offload-dit`, `--low-vram`, and `--offload-vae-cache` flags as `infer.py`.

---

## Repository Structure

```text
MoBack/
├── AGENTS.md                # End-to-end playbook for AI coding agents (Claude Code, Codex, Cursor, etc.)
├── CLAUDE.md                # Claude Code entrypoint referencing AGENTS.md
├── infer.py                 # CLI entrypoint for 4-step MoBack-Turbo background replacement
├── infer_t2v.py             # CLI entrypoint for Stage-1 aligned MLLM-DiT text-to-video inference
├── edit_keyframes.py        # Optional Gemini-compatible keyframe editor for Task C
├── scripts/                 # Zero-dependency environment, GPU/VRAM, mirror, and weight checker (check_env.py)
├── pipelines/               # Turbo editing pipeline, Stage-1 T2V pipeline, flow samplers, keyframe planner
├── models/                  # Model loaders, MoBack/WanT2V experts, Wan VAE, Qwen3-VL conditioner, LoRA/offload
├── ops/                     # Custom Triton kernels (VSA, RoPE, modulation, VAE padding) & FastVideo ops
├── video_io/                # Resolution alignment, clip sampling, Decord decoding, atomic MP4 export
├── comfyui/                 # Native ComfyUI custom nodes and example workflows
├── examples/                # Sample jobs.jsonl, t2v.jsonl, and keyframes.json templates
└── assets/                  # Branding, visual teaser, and architecture diagram
```

---

## Citation

If you find MoBack or MoBack-Turbo useful in your research or applications, please consider citing:

```bibtex
@article{moback2026,
  title   = {MoBack: End-to-End Video Background Replacement with Versatile Guidance},
  author  = {MoBack Authors},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## Acknowledgements & License

MoBack and MoBack-Turbo build upon and adapt components from the following open-source projects:

- **[Wan](https://github.com/Wan-Video/Wan2.1)** & **[VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun)** — Wan DiT backbone and causal 3D VAE
- **[LightX2V](https://github.com/ModelTC/LightX2V)** — Four-step distillation schedule and LoRA conventions
- **[FastVideo](https://github.com/hao-ai-lab/FastVideo)** — Forward Triton block-sparse attention kernels (adapted from commit [`10bdf5e`](https://github.com/hao-ai-lab/FastVideo/commit/10bdf5e076b8b2a0152a365bd0f0ebb4c7230a04); see [`ops/fastvideo/LICENSE`](ops/fastvideo/LICENSE))
- **[FlowPortal](https://github.com/gaowenshuo/FlowPortalRelease)** — Residual-corrected flow framework used in synthetic training pair construction for MoBack-100K

Pretrained model weights are subject to their respective licenses. This codebase is released under the **[Apache License 2.0](LICENSE)**.
