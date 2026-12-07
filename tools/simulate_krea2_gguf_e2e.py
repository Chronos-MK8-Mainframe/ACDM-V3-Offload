"""
Full End-to-End ComfyUI Inference Benchmark for Quantized GGUF (Krea-2-Turbo Q5_K_M, 8.26 GB).

Executes the real ComfyUI pipeline (Qwen3-VL-4B FP8 TE -> KSampler -> Qwen Image VAE -> PNG):
  - DiT:  Test_model/krea2_turbo-Q5_K_M.gguf (8.26 GB, Q5_K + F32 + F16)
  - TE:   Test_model/text_encoders/qwen3vl_4b_fp8_scaled.safetensors (CLIPType.KREA2)
  - VAE:  qwen_image_vae.safetensors

Compares:
  1. Stock ComfyUI-GGUF (UnetLoaderGGUF)
  2. DualStreamDiTLoader (ACDM V3 Native GGUF CUDA Kernels + Async RAM-to-VRAM Ring Offload)
"""

import argparse
import gc
import importlib
import os
import sys
import threading
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

COMFY_ROOT = r"C:\AI_Work\ComfyUI\ComfyUI"
TE_PATH = os.path.abspath("Test_model/text_encoders/qwen3vl_4b_fp8_scaled.safetensors")
VAE_PATH = r"C:\Users\rupa9\AppData\Local\Comfy-Desktop\ComfyUI-Shared\models\vae\qwen_image_vae.safetensors"
GGUF_PATH = os.path.abspath("Test_model/krea2_turbo-Q5_K_M.gguf")

for p in (COMFY_ROOT, TE_PATH, VAE_PATH, GGUF_PATH):
    if not os.path.exists(p):
        raise FileNotFoundError(f"Required path not found: {p}")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(COMFY_ROOT, "custom_nodes"))
sys.path.insert(0, COMFY_ROOT)
sys.path.insert(0, REPO_ROOT)

import numpy as np
from PIL import Image
import torch
try:
    import pynvml
    pynvml.nvmlInit()
    _NVML_H = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:
    _NVML_H = None

import folder_paths
import comfy.model_management as mm
import comfy.sd
import nodes
from ComfyUI_DualStreamCompression.nodes import DualStreamDiTLoader


def _nvml_used_mb() -> float:
    if _NVML_H is None:
        return 0.0
    return pynvml.nvmlDeviceGetMemoryInfo(_NVML_H).used / (1024**2)


def _run_with_nvml_peak(fn):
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
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prompt",
        type=str,
        default=(
            "a male contemporary dancer focused on dancing, Contrapposto pose, body contorted, "
            "wide angle, one hand outstretched mid-dance towards the camera, his face turned away "
            "from the camera, high contrast"
        ),
    )
    parser.add_argument("--seed", type=int, default=116520214979225)
    parser.add_argument("--tag", type=str, default="")
    args = parser.parse_args()

    sfx = f"_{args.tag}" if args.tag else ""
    out_a = f"Test_outputs/krea2_comfyui_gguf{sfx or '_baseline'}.png"
    out_b = f"Test_outputs/krea2_acdm_v3{sfx or '_offload'}.png"

    print("=" * 84)
    print("COMFYUI END-TO-END GGUF BENCHMARK: Krea-2-Turbo Q5_K_M (8.26 GB on 6 GB VRAM)")
    print("=" * 84)
    print(f"GPU:  {torch.cuda.get_device_name(0)} ({mm.get_total_memory()/1024**3:.2f} GB)")
    print(f"DiT:  {os.path.basename(GGUF_PATH)} ({os.path.getsize(GGUF_PATH)/1024**3:.2f} GB)")
    print(f"TE:   {os.path.basename(TE_PATH)}")
    print(f"VAE:  {os.path.basename(VAE_PATH)}")
    print("=" * 84 + "\n")

    prompt_pos = args.prompt
    width, height = 768, 768
    steps = 8
    cfg = 1.0
    seed = args.seed
    sampler_name = "er_sde"
    scheduler = "simple"

    # 1. Encode conditioning with Qwen3-VL-4B FP8 and unload TE to free System RAM + VRAM
    print(">>> [1/4] Encoding prompts with Qwen3-VL-4B FP8 Text Encoder (KREA2)...", flush=True)
    t0 = time.time()
    clip = comfy.sd.load_clip(
        ckpt_paths=[TE_PATH],
        embedding_directory=None,
        clip_type=comfy.sd.CLIPType.KREA2,
    )
    (cond_pos,) = nodes.CLIPTextEncode().encode(clip, prompt_pos)
    (cond_neg,) = nodes.ConditioningZeroOut().zero_out(cond_pos)
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()
    print(f"    Prompt encoded & TE unloaded in {time.time() - t0:.2f}s (NVML={_nvml_used_mb():.1f} MB)\n", flush=True)

    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(VAE_PATH))
    (latent_img,) = nodes.EmptyLatentImage().generate(width, height, 1)
    ksampler = nodes.KSampler()
    vae_dec = nodes.VAEDecode()

    # Register Test_model as unet folder so stock ComfyUI-GGUF UnetLoaderGGUF finds it
    folder_paths.add_model_folder_path("unet", os.path.dirname(GGUF_PATH))
    gguf_nodes = importlib.import_module("ComfyUI-GGUF.nodes")
    unet_loader_gguf = gguf_nodes.UnetLoaderGGUF()

    # -------------------------------------------------------------------------
    # Run A: Stock ComfyUI-GGUF (UnetLoaderGGUF)
    # -------------------------------------------------------------------------
    print(f">>> [2/4] Run A: Stock ComfyUI-GGUF UnetLoaderGGUF ({width}x{height}, {steps} steps)...", flush=True)
    t_load_a = time.time()
    (model_a,) = unet_loader_gguf.load_unet(os.path.basename(GGUF_PATH))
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
    arr_a = _save_comfy_image(img_a, out_a)
    print(f"    Load: {load_a_s:.2f}s | Sample ({steps} steps): {samp_a_s:.2f}s ({samp_a_s/steps:.2f}s/it) | "
          f"Alloc: {peak_vram_a:.1f} MB | nvidia-smi Peak: {peak_nvml_a:.1f} MB\n", flush=True)

    del lat_a, img_a
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Run B: ACDM V3 Native GGUF Offload (DualStreamDiTLoader)
    # -------------------------------------------------------------------------
    print(f">>> [3/4] Run B: ACDM V3 GGUF Async Offload ({width}x{height}, {steps} steps)...", flush=True)
    t_load_b = time.time()
    loader = DualStreamDiTLoader()
    (model_b,) = loader.load_offloaded_model(
        model_name=GGUF_PATH,
        precision="bf16",
        prefetch_slots=2,
        keep_phase1_resident=False,
    )
    load_b_s = time.time() - t_load_b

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

    del model_b
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    (img_b,) = vae_dec.decode(vae, lat_b)
    arr_b = _save_comfy_image(img_b, out_b)
    print(f"    Load: {load_b_s:.2f}s | Sample ({steps} steps): {samp_b_s:.2f}s ({samp_b_s/steps:.2f}s/it) | "
          f"Alloc: {peak_vram_b:.1f} MB | nvidia-smi Peak: {peak_nvml_b:.1f} MB\n", flush=True)

    fa = arr_a.astype(np.float32) / 255.0
    fb = arr_b.astype(np.float32) / 255.0
    mae = float(np.mean(np.abs(fa - fb)))
    mse = float(np.mean((fa - fb) ** 2))
    psnr = 20.0 * np.log10(1.0 / max(np.sqrt(mse), 1e-8))
    cos_sim = float(np.dot(fa.flatten(), fb.flatten()) / (np.linalg.norm(fa.flatten()) * np.linalg.norm(fb.flatten()) + 1e-8))

    print(">>> [4/4] End-to-End Krea-2-Turbo Q5_K_M Comparison Summary:")
    print(f"    Stock ComfyUI-GGUF:         {samp_a_s:6.2f}s ({samp_a_s/steps:.2f}s/step) | Alloc: {peak_vram_a:7.1f} MB | nvidia-smi Peak: {peak_nvml_a:7.1f} MB")
    print(f"    ACDM V3 GGUF Offload:       {samp_b_s:6.2f}s ({samp_b_s/steps:.2f}s/step) | Alloc: {peak_vram_b:7.1f} MB | nvidia-smi Peak: {peak_nvml_b:7.1f} MB")
    print(f"    Sampling Speedup vs Stock:  {samp_a_s/samp_b_s:.2f}x")
    print(f"    Generated Image Cosine Sim: {cos_sim*100:.4f}% | PSNR: {psnr:.2f} dB | MAE: {mae:.4f}")
    print("=" * 84)


if __name__ == "__main__":
    main()
