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

## 📊 Empirical Benchmarks (RTX 4050 Laptop `sm_89`, `6.00 GB` VRAM, Uncontended GPU)

### 1. Live ComfyUI Video Diffusion (`HunyuanVideo 13B AccVid 5-Step Q4_K_S`, `7.21 GiB`, `640x384`, 17 Frames)
Running a **13-billion-parameter, 60-block Video DiT** on **`6.00 GB` VRAM** using `llava-llama-3-8B-v1_1-Q4_K_M.gguf` + `clip_l.safetensors` (TE) and `hunyuan_video_vae_bf16.safetensors` (`VAEDecodeTiled`):

| Pipeline Mode | Sampling Time | Speed / Step | PyTorch Peak Alloc | Real `nvidia-smi` Peak (NVML) | Video Clip Parity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Stock `ComfyUI-GGUF` (`UnetLoaderGGUF`)** | 45.20 s | 9.04 s/it | 4,041.2 MB | 4,937.6 MB | Reference |
| **`DualStreamDiTLoader` (`video_min_vram`, Default Auto)** | **24.40 s (`1.85x` faster)** | **4.88 s/it** | **2,645.5 MB (`-34.5%`)** | **3,387.6 MB (`-31.4%`)** | **100.00% (`44.04 dB` PSNR)** |
| **`DualStreamDiTLoader` (`video_balanced`, `1200 MB` Pin)** | **22.95 s (`1.96x` faster)** | **4.59 s/it** | 4,010.3 MB | 4,779.6 MB | **100.00% (`44.04 dB` PSNR)** |

#### Full 5-Second Clip (`512x288`, 81 Frames @ 16 FPS, 5 Steps, Exported H.264 `.mp4`)
| Pipeline Mode | Sampling Time | Speed / Step | PyTorch Alloc | `nvidia-smi` Peak | Video Clip Parity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Stock `ComfyUI-GGUF`** | 88.21 s | 17.64 s/it | 3,579.2 MB | 5,005.6 MB | Reference |
| **`DualStreamDiTLoader` (`video_min_vram`, `slots=3`)** | **63.03 s (`1.40x` faster)** | **12.61 s/it** | **3,403.6 MB** | **4,687.6 MB (`-318 MB`)** | **99.975% (`36.71 dB` PSNR)** |

<p align="center">
  <img src="assets/hunyuan_frame_comparison.png" width="768" /><br/>
  <em>HunyuanVideo 13B 17-frame midpoint frame: visually identical (`MAE 0.0023`, `44.04 dB` PSNR) while cutting VRAM by 31.4% (`3.39 GB`) and running `1.85x–1.96x` faster than Stock `ComfyUI-GGUF`.</em>
</p>

<p align="center">
  <img src="assets/hunyuan_frame_comparison_5s.png" width="768" /><br/>
  <em>5.06-second (`81` frames @ 16 FPS) start / middle / end frames comparing Stock `ComfyUI-GGUF` (`88.21 s`) vs ACDM V3 (`63.03 s`, `1.40x` faster, `99.975%` cosine similarity).</em>
</p>

### 2. Live ComfyUI GGUF Generation (`Krea-2-Turbo Q5_K_M`, `8.26 GB`, `768x768`, 8 Steps, `er_sde` / `simple`, CFG `1.0`)
Running an **`8.26 GB` Q5_K_M GGUF** DiT on a **`6.00 GB` GPU** using `qwen3vl_4b_fp8_scaled.safetensors` (TE) and `qwen_image_vae.safetensors` (VAE):

| Prompt | Pipeline Mode | Sampling Time | Speed / Step | PyTorch Peak Alloc | Real `nvidia-smi` Peak (NVML) | Output Cosine Sim |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Dancer** | **Stock `ComfyUI-GGUF`** | 62.46 s | 7.81 s/it | 4,587.6 MB | 5,479.6 MB | 100.00% |
| **Dancer** | **`DualStreamDiTLoader` (ACDM V3 GGUF)** | **29.93 s (`2.09x`)** | **3.74 s/it** | **1,751.8 MB** | **2,507.6 MB (`-54.2%`)** | **99.4379%** |
| **Anime Mage** | **Stock `ComfyUI-GGUF`** | 60.91 s | 7.61 s/it | 4,589.4 MB | 5,479.6 MB | 100.00% |
| **Anime Mage** | **`DualStreamDiTLoader` (ACDM V3 GGUF)** | **29.48 s (`2.07x`)** | **3.69 s/it** | **1,753.2 MB** | **2,507.6 MB (`-54.2%`)** | **96.6258%** |

| Stock `ComfyUI-GGUF` (`5,479.6 MB` `nvidia-smi` Peak) | ACDM V3 GGUF Async Offload (`2,507.6 MB` `nvidia-smi` Peak) |
| :---: | :---: |
| <img src="assets/krea2_comfyui_gguf_baseline.png" width="384" /> | <img src="assets/krea2_acdm_v3_offload.png" width="384" /> |
| *Stock ComfyUI-GGUF (`62.46 s`)* | *ACDM V3 GGUF Offload (`29.93 s`, **2.09x faster**, `99.44%` CosSim)* |

<p align="center">
  <img src="assets/krea2_anime_side_by_side.png" width="768" />
</p>

### 3. Live ComfyUI Safetensors Generation (`Anima Turbo V11`, `768x768`, 8 Steps, `er_sde` / `simple`, CFG `4.0`)
Tested inside ComfyUI using `qwen_3_06b_base.safetensors` (TE) and `qwen_image_vae.safetensors` (VAE):

| Pipeline Mode | Sampling Time | Speed / Step | PyTorch Peak Alloc | Real `nvidia-smi` Peak (NVML) |
| :--- | :---: | :---: | :---: | :---: |
| **Stock ComfyUI `UNETLoader` (`BF16`)** | 8.40 s | 1.05 s/it | 3,778.2 MB | 4,241.6 MB |
| **`DualStreamDiTLoader` (ACDM V3 `INT8` Async Offload)** | **7.56 s (`1.11x` faster)** | **0.95 s/it** | **1,932.5 MB** | **2,369.6 MB (`44.1%` lower)** |

| Stock ComfyUI `BF16` (`4,241.6 MB` `nvidia-smi` Peak) | ACDM V3 `INT8` Async Offload (`2,369.6 MB` `nvidia-smi` Peak) |
| :---: | :---: |
| <img src="assets/comfy_baseline_bf16.png" width="384" /> | <img src="assets/comfy_acdm_v3_int8_offload.png" width="384" /> |
| *Stock BF16 baseline (`8.40 s`)* | *ACDM V3 Offload (`7.56 s`, **1.11x faster**, zero banding)* |

### 4. Full 24-Block End-to-End Inference (`anima_turboV11.safetensors`, `M=1024`, All 10 Projections/Block)
| Execution Mode | Peak VRAM | 24-Block Latency | Speed Retention | End-to-End Cosine Sim |
| :--- | :---: | :---: | :---: | :---: |
| **Full-VRAM BF16 (`cuBLAS`)** | 3,629.5 MB | 132.73 ms | 100.0% | 100.000% |
| **Async RAM-Offload ACDM INT8 (2-Slot Ring)** | **1,474.1 MB (59.4% Saved)** | **180.43 ms** | **73.6%** | **99.9877%** |

### 5. Layer-Level Accuracy & Kernel Latency (`M=4096`, `BF16`)
| Shape | Baseline cuBLAS | Naive Python INT8 | ACDM V3 Fused WMMA | **ACDM V3 Fast (Dequant+cuBLAS)** |
| :--- | :---: | :---: | :---: | :---: |
| **`[4096, 2048, 2048]`** (Core Linear) | 1.307 ms | 2.236 ms | 2.753 ms | **1.447 ms (1.55x vs Naive)** |
| **`[4096, 2048, 6144]`** (Fused QKV) | 3.815 ms | 7.239 ms | 8.158 ms | **4.209 ms (1.72x vs Naive)** |
| **`[4096, 2048, 8192]`** (MLP Up) | 5.075 ms | 9.625 ms | 10.800 ms | **5.540 ms (1.74x vs Naive)** |

- **Single-Layer Mean Cosine Similarity (12 sampled Phase 2/3 layers):** **99.9980%** (`0.636%` mean relative error vs. `9.57%` with legacy INT4).

---

## 🛠️ Repository Architecture

* [`acdm_packer.py`](./acdm_packer.py): High-accuracy Block-32 `INT8` packer (`pack_acdm_int8_weights`), base `.safetensors` decomposer (`decompose_safetensors_for_offload`), and native `.gguf` decomposer (`decompose_gguf_for_offload`) with multi-family block grouping (`double_blocks` + `single_blocks`, `blocks`) and hybrid static block pinning (`static_pin_budget_mb`).
* [`acdm_kernels.py`](./acdm_kernels.py): Auto-compiled NVRTC CUDA runtime for Ampere (`sm_80`/`sm_86`) & Ada (`sm_89`) with persistent PTX disk cache, Video Kernel Profile (`set_kernel_profile("video")`: `128 MB` capped scratchpad, TF32, `GROUP_M=16`), multi-tile `cp.async` fused WMMA kernel, `dequant_add` + cuBLAS fast path, and native GGML dequantization kernels (`Q4_0`, `Q5_0`, `Q8_0`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K` via `acdm::gguf_quant_linear`).
* [`acdm_offload.py`](./acdm_offload.py): Asynchronous RAM-to-VRAM engine (`AsyncBlockPrefetcher`) with adaptive `cudaHostAlloc` pinned pool + pageable bounce-slot fallback, automatic scratchpad release on eviction, and a 2–4 slot VRAM ring buffer.
* [`acdm_layers.py`](./acdm_layers.py): `ACDMLinear`, `ACDMGGUFLinear`, `ACDMOffloadedLinear`, `ACDMFusedQKVLinear`, `ACDMFusedGateUpLinear`, `attach_offload_hooks`, and `ACDMGraphRunner`.
* [`ComfyUI_DualStreamCompression/`](./ComfyUI_DualStreamCompression): ComfyUI custom node (`DualStreamDiTLoader`) using zero-RAM `meta`-skeleton instantiation, ComfyUI `process_unet_state_dict` remapping (`HunyuanVideo`, `Krea2`, `Anima`, `Wan`), and automatic `auto | video_min_vram | video_balanced | image` profiling.
* [`tests/`](./tests): [`test_acdm_kernels.py`](./tests/test_acdm_kernels.py), [`test_offload_pipeline.py`](./tests/test_offload_pipeline.py), and [`test_gguf_kernels.py`](./tests/test_gguf_kernels.py) automated CUDA kernel, GGUF parity (`Q3_K`–`Q8_0`), Video profile, and multi-step async offload suites.
* [`tools/`](./tools) & [`benchmark_v3_offload.py`](./benchmark_v3_offload.py): Real-model verification (`tools/test_cuda_inference.py`, `tools/simulate_comfyui_e2e.py`, `tools/simulate_krea2_gguf_e2e.py`, `tools/simulate_hunyuan_video_e2e.py`).

---

## 🚀 Running Tests & Benchmarks

```powershell
# 1. Multi-arch CUDA kernel & autotuner unit tests
.\.venv\Scripts\python.exe tests/test_acdm_kernels.py

# 2. Native GGUF dequantization kernels (Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K)
.\.venv\Scripts\python.exe tests/test_gguf_kernels.py

# 3. Async RAM-to-VRAM ring-buffer offload tests (INT8 & Lossless BF16)
.\.venv\Scripts\python.exe tests/test_offload_pipeline.py

# 4. Kernel micro-benchmarks
.\.venv\Scripts\python.exe benchmark_v3_offload.py

# 5. Real-model 24-block offloaded inference benchmark (anima_turboV11.safetensors)
.\.venv\Scripts\python.exe tools/test_cuda_inference.py
```

---

## ⚖️ License & Terms of Use

**NO LICENSE GRANTED.**

Copyright © 2026. All rights reserved.

This repository, its architectural designs, algorithms, code, and documentation are strictly proprietary research materials. No permission is granted to copy, distribute, modify, reverse engineer, sublicense, or use this work for any purpose (commercial or non-commercial) without explicit prior written authorization from the author/host.
