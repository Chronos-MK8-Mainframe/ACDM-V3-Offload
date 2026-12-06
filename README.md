# ACDM V3: High-Accuracy Offloaded Diffusion Transformer Inference

<div align="center">

# 🔴 RESEARCH IN PROGRESS — EXPERIMENTAL WORK 🔴
### ⚠️ DO NOT USE IN PRODUCTION. THIS IS AN ACTIVE RESEARCH PROJECT AND WILL TAKE TIME TO PROGRESS. ⚠️

***All Rights Reserved. No open-source license is granted. Any use, commercial distribution, reproduction, or deployment of this work without explicit written permission from the author/host is strictly prohibited.***

</div>

---

## 📌 Executive Summary

**ACDM V3 (Anchor-Compressed Delta Models — High-Accuracy Offloaded Inference)** shifts focus from aggressive lossy compression to **near-lossless, VRAM-minimized inference via asynchronous RAM-to-VRAM offloading** paired with **auto-compiled, auto-tuned CUDA kernels for NVIDIA RTX 30-series (Ampere `sm_80`/`sm_86`) and RTX 40-series (Ada Lovelace `sm_89`) GPUs**.

Instead of streaming full `BF16`/`FP16` weights over PCIe every denoising step (which bottlenecks PCIe) or shrinking weights with lossy INT4 (which incurs ~9.6% per-layer relative error):
1. **VRAM-Resident Phase Anchors ($X^*$):** Shared `BF16`/`FP16` geometric foundation anchors stay pinned in VRAM (~264 MB for Cosmos DiT 4B) and are never transferred over PCIe after load.
2. **Pinned-RAM Block-32 `INT8` Residuals ($\Delta_i$):** Only zero-centered layer variations are quantized to signed 8-bit (`[-127, 127]`) with Block-32 scaling and stored in a single contiguous page-locked host RAM pool—cutting PCIe transfer volume **in half** while achieving **99.998% single-layer cosine similarity** and **99.988% end-to-end 24-block cosine similarity** (`0.636%` per-layer relative error).
3. **Optional Lossless `BF16`/`FP16` Streaming Mode:** Supports 100% bit-exact weight streaming through the exact same double-buffered DMA ring buffer.
4. **Auto-Compiled Multi-Arch CUDA Runtime (`sm_80` / `sm_86` / `sm_89`):** Dynamically discovers PyTorch/CUDA NVRTC, compiles for the active GPU's compute capability, caches PTX on disk (`.acdm_cache/`), and runs either a single-pass NVRTC `dequant_add` + native cuBLAS fast path (reusing a single 32 MB VRAM scratchpad) or a zero-scratchpad `cp.async` fused WMMA kernel with multi-tile autotuning.

---

## 📊 Empirical Benchmarks (`Test_model/anima_turboV11.safetensors`, RTX 4050 Laptop `sm_89`, `BF16`)

### 1. Full 24-Block End-to-End Inference (`M=1024`, All 10 Projections/Block)
| Execution Mode | Peak VRAM | 24-Block Latency | Speed Retention | End-to-End Cosine Sim |
| :--- | :---: | :---: | :---: | :---: |
| **Full-VRAM BF16 (`cuBLAS`)** | 3,629.5 MB | 132.97 ms | 100.0% | 100.000% |
| **Async RAM-Offload ACDM INT8 (2-Slot Ring)** | **1,474.1 MB (59.4% Saved)** | **182.69 ms** | **72.8%** | **99.9877%** |

### 2. Layer-Level Accuracy & Kernel Latency (`M=4096`, `BF16`)
| Shape | Baseline cuBLAS | Naive Python INT8 | ACDM V3 Fused WMMA | **ACDM V3 Fast (Dequant+cuBLAS)** |
| :--- | :---: | :---: | :---: | :---: |
| **`[4096, 2048, 2048]`** (Core Linear) | 1.310 ms | 2.247 ms | 2.865 ms | **1.498 ms (1.50x vs Naive)** |
| **`[4096, 2048, 6144]`** (Fused QKV) | 3.877 ms | 7.268 ms | 8.279 ms | **4.264 ms (1.70x vs Naive)** |
| **`[4096, 2048, 8192]`** (MLP Up) | 5.137 ms | 9.662 ms | 10.985 ms | **5.619 ms (1.72x vs Naive)** |

- **Single-Layer Mean Cosine Similarity (12 sampled Phase 2/3 layers):** **99.9980%** (`0.636%` mean relative error vs. `9.57%` with legacy INT4).

### 3. Live ComfyUI End-to-End Generation (`Anima Turbo V11`, `768x768`, 12 Steps, `er_sde` / `simple`, CFG `4.0`)
Tested inside ComfyUI using `qwen_3_06b_base.safetensors` (TE) and `qwen_image_vae.safetensors` (VAE) on an RTX 4050 Laptop GPU (`6.00 GB` VRAM):

| Pipeline Mode | Sampling Time | Speed / Step | PyTorch Peak Alloc | Real `nvidia-smi` Peak (NVML) |
| :--- | :---: | :---: | :---: | :---: |
| **Stock ComfyUI `UNETLoader` (`BF16`)** | 12.67 s | 1.06 s/it | 3,779.1 MB | 4,272.7 MB |
| **`DualStreamDiTLoader` (ACDM V3 `INT8` Async Offload)** | **11.75 s (`1.08x` faster)** | **0.98 s/it** | **1,932.2 MB** | **2,477.0 MB (`42.0%` lower)** |

| Stock ComfyUI `BF16` (`4,272.7 MB` `nvidia-smi` Peak) | ACDM V3 `INT8` Async Offload (`2,477.0 MB` `nvidia-smi` Peak) |
| :---: | :---: |
| <img src="assets/comfy_baseline_bf16.png" width="384" /> | <img src="assets/comfy_acdm_v3_int8_offload.png" width="384" /> |
| *Stock BF16 baseline (`12.67 s`)* | *ACDM V3 Offload (`11.75 s`, razor-sharp, zero banding)* |

---

## 🛠️ Repository Architecture

* [`acdm_packer.py`](./acdm_packer.py): High-accuracy Block-32 `INT8` packer (`pack_acdm_int8_weights`) and direct base-model decomposer (`decompose_safetensors_for_offload`) with automatic consecutive-cosine-similarity phase detection.
* [`acdm_kernels.py`](./acdm_kernels.py): Auto-compiled NVRTC CUDA runtime for Ampere (`sm_80`/`sm_86`) & Ada (`sm_89`) with persistent PTX disk cache, multi-tile (`64x64`, `128x64`, `64x128`, `128x128`) `cp.async` fused WMMA kernel, autotuner, and single-pass `dequant_add` + cuBLAS fast path (`acdm::dual_stream_int8_linear`).
* [`acdm_offload.py`](./acdm_offload.py): Asynchronous RAM-to-VRAM engine (`AsyncBlockPrefetcher`) packing per-block payloads into a single contiguous page-locked host pool (`cudaHostAlloc`) and streaming over a dedicated CUDA copy stream into a 2–3 slot VRAM ring buffer.
* [`acdm_layers.py`](./acdm_layers.py): `ACDMLinear`, `ACDMOffloadedLinear`, `ACDMFusedQKVLinear`, `ACDMFusedGateUpLinear`, `attach_offload_hooks`, and `ACDMGraphRunner`.
* [`ComfyUI_DualStreamCompression/`](./ComfyUI_DualStreamCompression): ComfyUI custom node (`Load High-Accuracy DiT (ACDM Offload) 🚀`) loading standard `.safetensors` models directly into the async offload engine.
* [`tests/test_acdm_kernels.py`](./tests/test_acdm_kernels.py) & [`tests/test_offload_pipeline.py`](./tests/test_offload_pipeline.py): Automated kernel, autotuner, CUDA Graph, and multi-step async offload verification suites.
* [`tools/test_cuda_inference.py`](./tools/test_cuda_inference.py) & [`benchmark_v3_offload.py`](./benchmark_v3_offload.py): Real-model Cosmos DiT (`Test_model/anima_turboV11.safetensors`) validation and micro-benchmark suites.

---

## 🚀 Running Tests & Benchmarks

```powershell
# 1. Multi-arch CUDA kernel & autotuner unit tests
.\.venv\Scripts\python.exe tests/test_acdm_kernels.py

# 2. Async RAM-to-VRAM ring-buffer offload tests (INT8 & Lossless BF16)
.\.venv\Scripts\python.exe tests/test_offload_pipeline.py

# 3. Kernel micro-benchmarks
.\.venv\Scripts\python.exe benchmark_v3_offload.py

# 4. Real-model 24-block offloaded inference benchmark (anima_turboV11.safetensors)
.\.venv\Scripts\python.exe tools/test_cuda_inference.py
```

---

## ⚖️ License & Terms of Use

**NO LICENSE GRANTED.**

Copyright © 2026. All rights reserved.

This repository, its architectural designs, algorithms, code, and documentation are strictly proprietary research materials. No permission is granted to copy, distribute, modify, reverse engineer, sublicense, or use this work for any purpose (commercial or non-commercial) without explicit prior written authorization from the author/host.
