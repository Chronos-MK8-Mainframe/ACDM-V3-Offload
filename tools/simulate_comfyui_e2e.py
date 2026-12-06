"""
Full End-to-End ComfyUI Inference Simulation for Project ACDM V3.

Executes the real ComfyUI pipeline (Text Encoder -> KSampler -> VAE Decode -> PNG):
  - DiT:  Test_model/anima_turboV11.safetensors
  - TE:   qwen_3_06b_base.safetensors
  - VAE:  qwen_image_vae.safetensors

Compares:
  1. Standard ComfyUI UNETLoader (Uncompressed BF16, ComfyUI default memory management)
  2. DualStreamDiTLoader (ACDM V3 High-Accuracy INT8 + Async RAM-to-VRAM 2-Slot Offload)

Saves side-by-side PNG outputs in Test_outputs/ and reports sampling speed, peak VRAM, and image parity.
"""

import gc
import os
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

COMFY_ROOT = r"C:\AI_Work\ComfyUI\ComfyUI"
TE_PATH = r"C:\Users\rupa9\AppData\Local\Comfy-Desktop\ComfyUI-Shared\models\text_encoders\qwen_3_06b_base.safetensors"
VAE_PATH = r"C:\Users\rupa9\AppData\Local\Comfy-Desktop\ComfyUI-Shared\models\vae\qwen_image_vae.safetensors"
DIT_PATH = os.path.abspath("Test_model/anima_turboV11.safetensors")

for p in (COMFY_ROOT, TE_PATH, VAE_PATH, DIT_PATH):
    if not os.path.exists(p):
        raise FileNotFoundError(f"Required path not found: {p}")

# Add project root & ComfyUI root
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, COMFY_ROOT)

import numpy as np
from PIL import Image
import torch
try:
    import pynvml
    pynvml.nvmlInit()
    _NVML_H = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:
    _NVML_H = None

import comfy.model_management as mm
import comfy.sd
import nodes
from ComfyUI_DualStreamCompression.nodes import DualStreamDiTLoader


def _nvml_used_mb() -> float:
    if _NVML_H is None:
        return 0.0
    return pynvml.nvmlDeviceGetMemoryInfo(_NVML_H).used / (1024**2)


def _run_with_nvml_peak(fn):
    import threading
    peak = [_nvml_used_mb()]
    stop = threading.Event()
    def _poll():
        while not stop.is_set():
            v = _nvml_used_mb()
            if v > peak[0]:
                peak[0] = v
            stop.wait(0.05)
    t = threading.Thread(target=_poll, daemon=True)
    t.start()
    try:
        res = fn()
    finally:
        stop.set()
        t.join(timeout=1.0)
    return res, peak[0]


def _save_comfy_image(img_tensor: torch.Tensor, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    arr = (img_tensor[0].detach().cpu().float().clamp(0, 1).numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(arr).save(out_path)
    return arr


def main():
    print("=" * 80)
    print("COMFYUI END-TO-END INFERENCE SIMULATION: Anima Turbo V11 (BF16 vs ACDM V3 Offload)")
    print("=" * 80)
    print(f"ComfyUI Root: {COMFY_ROOT}")
    print(f"GPU:          {torch.cuda.get_device_name(0)} ({mm.get_total_memory()/1024**3:.2f} GB)")
    print(f"TE:           {os.path.basename(TE_PATH)}")
    print(f"VAE:          {os.path.basename(VAE_PATH)}")
    print(f"DiT:          {os.path.basename(DIT_PATH)}")
    print("=" * 80 + "\n")

    prompt_pos = (
        "masterpiece, best quality, score_7, safe, anime, 1girl, sunset sky, "
        "detailed hair, sharp line art, vibrant lighting"
    )
    prompt_neg = "worst quality, low quality"
    width, height = 768, 768
    steps = 12
    cfg = 4.0
    seed = 206006913779084
    sampler_name = "er_sde"
    scheduler = "simple"

    # 1. Encode conditioning with qwen_3_06b_base.safetensors
    print(">>> [1/4] Encoding prompts with Qwen 0.6B Text Encoder...", flush=True)
    t0 = time.time()
    clip = comfy.sd.load_clip(
        ckpt_paths=[TE_PATH],
        embedding_directory=None,
        clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION,
    )
    clip_enc = nodes.CLIPTextEncode()
    (cond_pos,) = clip_enc.encode(clip, prompt_pos)
    (cond_neg,) = clip_enc.encode(clip, prompt_neg)
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()
    print(f"    Prompt encoded and TE unloaded in {time.time() - t0:.2f}s\n", flush=True)

    # Load VAE
    vae_sd = comfy.utils.load_torch_file(VAE_PATH)
    vae = comfy.sd.VAE(sd=vae_sd)
    del vae_sd

    (latent_img,) = nodes.EmptyLatentImage().generate(width, height, 1)
    ksampler = nodes.KSampler()
    vae_dec = nodes.VAEDecode()

    # -------------------------------------------------------------------------
    # Run A: Standard ComfyUI BF16 UNETLoader
    # -------------------------------------------------------------------------
    print(f">>> [2/4] Run A: Standard ComfyUI BF16 ({width}x{height}, {steps} steps)...", flush=True)
    t_load_a = time.time()
    model_a = comfy.sd.load_diffusion_model(DIT_PATH)
    load_a_s = time.time() - t_load_a

    torch.cuda.reset_peak_memory_stats()
    t_samp_a = time.time()
    (lat_a,), peak_nvml_a = _run_with_nvml_peak(
        lambda: ksampler.sample(
            model_a, seed, steps, cfg, sampler_name, scheduler, cond_pos, cond_neg, latent_img, denoise=1.0
        )
    )
    torch.cuda.synchronize()
    samp_a_s = time.time() - t_samp_a
    peak_vram_a = torch.cuda.max_memory_allocated() / (1024**2)

    del model_a
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    (img_a,) = vae_dec.decode(vae, lat_a)
    arr_a = _save_comfy_image(img_a, "Test_outputs/comfy_baseline_bf16.png")
    print(f"    Load: {load_a_s:.2f}s | Sample ({steps} steps): {samp_a_s:.2f}s ({samp_a_s/steps:.2f}s/it) | "
          f"Peak Alloc: {peak_vram_a:.1f} MB | Peak nvidia-smi: {peak_nvml_a:.1f} MB\n", flush=True)

    del lat_a, img_a
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Run B: ACDM V3 High-Accuracy INT8 + Async RAM-to-VRAM Offload
    # -------------------------------------------------------------------------
    print(f">>> [3/4] Run B: ACDM V3 INT8 Async RAM-Offload ({width}x{height}, {steps} steps)...", flush=True)
    t_load_b = time.time()
    loader = DualStreamDiTLoader()
    (model_b,) = loader.load_offloaded_model(
        model_name=DIT_PATH,
        mode="acdm_int8_offload",
        precision="bf16",
        prefetch_slots=2,
        keep_phase1_resident=True,
    )
    load_b_s = time.time() - t_load_b
    nvml_b_load = _nvml_used_mb()

    torch.cuda.reset_peak_memory_stats()
    t_samp_b = time.time()
    (lat_b,), peak_nvml_b = _run_with_nvml_peak(
        lambda: ksampler.sample(
            model_b, seed, steps, cfg, sampler_name, scheduler, cond_pos, cond_neg, latent_img, denoise=1.0
        )
    )
    torch.cuda.synchronize()
    samp_b_s = time.time() - t_samp_b
    peak_vram_b = torch.cuda.max_memory_allocated() / (1024**2)

    # Evict DiT before VAEDecode (since Qwen VAE itself allocates ~5 GB during non-tiled decode)
    del model_b
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    (img_b,) = vae_dec.decode(vae, lat_b)
    arr_b = _save_comfy_image(img_b, "Test_outputs/comfy_acdm_v3_int8_offload.png")
    print(f"    Load: {load_b_s:.2f}s (NVML={nvml_b_load:.1f} MB) | Sample ({steps} steps): {samp_b_s:.2f}s ({samp_b_s/steps:.2f}s/it) | "
          f"Peak Alloc: {peak_vram_b:.1f} MB | Peak nvidia-smi: {peak_nvml_b:.1f} MB\n", flush=True)

    # -------------------------------------------------------------------------
    # Image & Performance Comparison
    # -------------------------------------------------------------------------
    fa = arr_a.astype(np.float32) / 255.0
    fb = arr_b.astype(np.float32) / 255.0
    mae = float(np.mean(np.abs(fa - fb)))
    mse = float(np.mean((fa - fb) ** 2))
    psnr = 20.0 * np.log10(1.0 / max(np.sqrt(mse), 1e-8))
    cos_sim = float(np.dot(fa.flatten(), fb.flatten()) / (np.linalg.norm(fa.flatten()) * np.linalg.norm(fb.flatten()) + 1e-8))

    print(">>> [4/4] End-to-End ComfyUI Comparison Summary:")
    print(f"    Baseline BF16 Sampling:     {samp_a_s:6.2f}s ({samp_a_s/steps:.2f}s/step) | Alloc: {peak_vram_a:7.1f} MB | nvidia-smi Peak: {peak_nvml_a:7.1f} MB")
    print(f"    ACDM V3 Offload Sampling:   {samp_b_s:6.2f}s ({samp_b_s/steps:.2f}s/step) | Alloc: {peak_vram_b:7.1f} MB | nvidia-smi Peak: {peak_nvml_b:7.1f} MB")
    print(f"    Sampling Speedup vs Stock:  {samp_a_s/samp_b_s:.2f}x")
    print(f"    Generated Image Cosine Sim: {cos_sim*100:.4f}% | PSNR: {psnr:.2f} dB | MAE: {mae:.4f}")
    print(f"    Saved PNGs: Test_outputs/comfy_baseline_bf16.png & Test_outputs/comfy_acdm_v3_int8_offload.png")
    print("=" * 80)


if __name__ == "__main__":
    main()
