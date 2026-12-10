"""
Full End-to-End ComfyUI Video Inference Benchmark: HunyuanVideo 13B (AccVid 5-Step Q4_K_S, 7.74 GB).

Executes the real ComfyUI Video pipeline on 6 GB VRAM:
  - DiT:  Test_model/hunyuan_video/hunyuan_video_accvid_t2v-5-steps_Q4_K_S.gguf (7.74 GB, 60 blocks)
  - TE1:  Test_model/hunyuan_video/llava-llama-3-8B-v1_1-Q4_K_M.gguf (4.92 GB, Q4_K_M)
  - TE2:  Test_model/hunyuan_video/split_files/text_encoders/clip_l.safetensors (246 MB)
  - VAE:  Test_model/hunyuan_video/split_files/vae/hunyuan_video_vae_bf16.safetensors (493 MB, tiled decode)

Compares:
  1. Stock ComfyUI-GGUF (UnetLoaderGGUF)
  2. DualStreamDiTLoader (ACDM V3 Video Profile: 128 MB Scratchpad Cap + 3-Slot Ring + Hybrid Static Pinning)
"""

import argparse
import gc
import importlib.util
import os
import sys
import threading
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

COMFY_ROOT = r"C:\AI_Work\ComfyUI\ComfyUI"
HV_DIR = os.path.abspath("Test_model/hunyuan_video")
DIT_PATH = os.path.join(HV_DIR, "hunyuan_video_accvid_t2v-5-steps_Q4_K_S.gguf")
LLAVA_PATH = os.path.join(HV_DIR, "llava-llama-3-8B-v1_1-Q4_K_M.gguf")
CLIP_L_PATH = os.path.join(HV_DIR, "split_files", "text_encoders", "clip_l.safetensors")
VAE_PATH = os.path.join(HV_DIR, "split_files", "vae", "hunyuan_video_vae_bf16.safetensors")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(COMFY_ROOT, "custom_nodes"))
sys.path.insert(0, COMFY_ROOT)
sys.path.insert(0, REPO_ROOT)

import numpy as np
from PIL import Image, ImageDraw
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
import comfy.utils
import nodes
from comfy_extras.nodes_flux import FluxGuidance
from comfy_extras.nodes_hunyuan import EmptyHunyuanLatentVideo
from comfy_extras.nodes_model_advanced import ModelSamplingSD3
from ComfyUI_DualStreamCompression.nodes import DualStreamDiTLoader


def _load_comfyui_gguf_module():
    pkg_dir = os.path.join(COMFY_ROOT, "custom_nodes", "ComfyUI-GGUF")
    spec = importlib.util.spec_from_file_location(
        "ComfyUI_GGUF",
        os.path.join(pkg_dir, "__init__.py"),
        submodule_search_locations=[pkg_dir],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ComfyUI_GGUF"] = mod
    spec.loader.exec_module(mod)
    return mod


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


def _save_video_outputs(
    img_tensor: torch.Tensor,
    webp_path: str,
    mp4_path: str,
    mid_png_path: str,
    fps: int = 16,
) -> np.ndarray:
    import av

    os.makedirs(os.path.dirname(webp_path), exist_ok=True)
    arr = (img_tensor.detach().cpu().float().clamp(0, 1).numpy() * 255.0).round().astype(np.uint8)
    frames = [Image.fromarray(arr[i]) for i in range(arr.shape[0])]
    frames[0].save(
        webp_path,
        save_all=True,
        append_images=frames[1:],
        duration=max(16, int(round(1000.0 / fps))),
        loop=0,
        lossless=False,
        quality=90,
    )
    container = av.open(mp4_path, mode="w")
    stream = container.add_stream("h264", rate=fps)
    stream.width = arr.shape[2]
    stream.height = arr.shape[1]
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "18", "preset": "fast"}
    for i in range(arr.shape[0]):
        vf = av.VideoFrame.from_ndarray(arr[i], format="rgb24")
        for pkt in stream.encode(vf):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()

    mid_idx = arr.shape[0] // 2
    frames[mid_idx].save(mid_png_path)
    return arr


def _cleanup_vram():
    gc.collect()
    mm.unload_all_models()
    if hasattr(mm, "cleanup_models_gc"):
        mm.cleanup_models_gc()
    mm.soft_empty_cache(force=True)
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--length", type=int, default=17)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--slots", type=int, default=0, help="Override prefetch_slots (0=profile default)")
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--profile", type=str, default="video_min_vram", choices=["video_balanced", "video_min_vram"])
    parser.add_argument("--seed", type=int, default=424242)
    args = parser.parse_args()
    sfx = f"_{args.tag}" if args.tag else ""

    for p in (COMFY_ROOT, DIT_PATH, LLAVA_PATH, CLIP_L_PATH, VAE_PATH):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Required file missing: {p}")

    folder_paths.add_model_folder_path("unet", HV_DIR)
    gguf_mod = importlib.import_module("ComfyUI-GGUF.nodes")
    UnetLoaderGGUF = gguf_mod.UnetLoaderGGUF
    DualCLIPLoaderGGUF = gguf_mod.DualCLIPLoaderGGUF

    print("=" * 88)
    print("COMFYUI VIDEO E2E BENCHMARK: HunyuanVideo 13B AccVid 5-Step Q4_K_S (7.74 GB on 6 GB VRAM)")
    print("=" * 88)
    print(f"GPU:      {torch.cuda.get_device_name(0)} ({mm.get_total_memory()/1024**3:.2f} GB) | Idle NVML: {_nvml_used_mb():.1f} MB")
    print(f"DiT:      {os.path.basename(DIT_PATH)} ({os.path.getsize(DIT_PATH)/1024**3:.2f} GB)")
    print(f"TE:       {os.path.basename(LLAVA_PATH)} + {os.path.basename(CLIP_L_PATH)}")
    print(f"VAE:      {os.path.basename(VAE_PATH)} (tiled 3D decode)")
    print(f"Video:    {args.width}x{args.height}, {args.length} frames ({args.length/args.fps:.2f}s @ {args.fps}fps), {args.steps} steps | profile={args.profile}")
    print("=" * 88 + "\n")

    prompt_pos = (
        "anime aesthetic cinematic shot, a silver-haired magical swordswoman standing under drifting "
        "cherry blossom petals at sunset, golden light rays, gentle hair and cloak movement in wind, smooth motion"
    )

    # 1. Encode conditioning with Q4_K_M LLaVA-Llama3 + CLIP-L and immediately free TE
    print(">>> [1/4] Encoding Video prompt with LLaVA-Llama3 Q4_K_M + CLIP-L...", flush=True)
    t0 = time.time()
    clip_loader = DualCLIPLoaderGGUF()
    clip = clip_loader.load_patcher(
        [LLAVA_PATH, CLIP_L_PATH],
        comfy.sd.CLIPType.HUNYUAN_VIDEO,
        clip_loader.load_data([LLAVA_PATH, CLIP_L_PATH]),
    )
    (cond_raw,) = nodes.CLIPTextEncode().encode(clip, prompt_pos)
    (cond_pos,) = FluxGuidance().execute(cond_raw, guidance=6.0)
    (cond_neg,) = nodes.ConditioningZeroOut().zero_out(cond_pos)
    del clip, clip_loader, cond_raw
    _cleanup_vram()
    print(f"    Prompt encoded & TE unloaded in {time.time() - t0:.2f}s (NVML={_nvml_used_mb():.1f} MB)\n", flush=True)

    vae_sd = comfy.utils.load_torch_file(VAE_PATH)
    vae = comfy.sd.VAE(sd=vae_sd)
    del vae_sd

    (latent_vid,) = EmptyHunyuanLatentVideo().execute(args.width, args.height, args.length, 1)
    ksampler = nodes.KSampler()
    vae_dec = nodes.VAEDecodeTiled()
    sd3_shift = ModelSamplingSD3()

    # -------------------------------------------------------------------------
    # Run A: Stock ComfyUI-GGUF UnetLoaderGGUF
    # -------------------------------------------------------------------------
    print(f">>> [2/4] Run A: Stock ComfyUI-GGUF ({args.width}x{args.height}x{args.length}, {args.steps} steps)...", flush=True)
    t_load_a = time.time()
    (model_a,) = UnetLoaderGGUF().load_unet(os.path.basename(DIT_PATH))
    (model_a,) = sd3_shift.patch(model_a, shift=7.0)
    load_a_s = time.time() - t_load_a

    torch.cuda.reset_peak_memory_stats()
    t_samp_a = time.time()
    (lat_a,), peak_nvml_a = _run_with_nvml_peak(
        lambda: ksampler.sample(
            model_a, args.seed, args.steps, 1.0, "euler", "simple", cond_pos, cond_neg, latent_vid, denoise=1.0
        )
    )
    torch.cuda.synchronize()
    samp_a_s = time.time() - t_samp_a
    peak_vram_a = torch.cuda.max_memory_allocated() / (1024**2)

    del model_a
    _cleanup_vram()

    with torch.inference_mode():
        (img_a,) = vae_dec.decode(vae, lat_a, tile_size=256, overlap=64, temporal_size=16, temporal_overlap=4)
    arr_a = _save_video_outputs(
        img_a,
        f"Test_outputs/hunyuan_comfyui_gguf{sfx}.webp",
        f"Test_outputs/hunyuan_comfyui_gguf{sfx}.mp4",
        f"Test_outputs/hunyuan_comfyui_gguf{sfx}_mid.png",
        fps=args.fps,
    )
    print(f"    Load: {load_a_s:.2f}s | Sample ({args.steps} steps): {samp_a_s:.2f}s ({samp_a_s/args.steps:.2f}s/it) | "
          f"Alloc: {peak_vram_a:.1f} MB | nvidia-smi Peak: {peak_nvml_a:.1f} MB\n", flush=True)

    del lat_a, img_a
    _cleanup_vram()

    # -------------------------------------------------------------------------
    # Run B: ACDM V3 Video Profile (Native GGUF + Async Ring + Capped Scratchpad)
    # -------------------------------------------------------------------------
    print(f">>> [3/4] Run B: ACDM V3 Video Profile ({args.profile}, {args.width}x{args.height}x{args.length}, {args.steps} steps)...", flush=True)
    t_load_b = time.time()
    loader = DualStreamDiTLoader()
    eff_slots = args.slots if args.slots >= 2 else (3 if args.profile == "video_balanced" else 2)
    (model_b,) = loader.load_offloaded_model(
        model_name=DIT_PATH,
        precision="bf16",
        prefetch_slots=eff_slots,
        keep_phase1_resident=False,
        profile=args.profile,
    )
    (model_b,) = sd3_shift.patch(model_b, shift=7.0)
    load_b_s = time.time() - t_load_b

    torch.cuda.reset_peak_memory_stats()
    t_samp_b = time.time()
    (lat_b,), peak_nvml_b = _run_with_nvml_peak(
        lambda: ksampler.sample(
            model_b, args.seed, args.steps, 1.0, "euler", "simple", cond_pos, cond_neg, latent_vid, denoise=1.0
        )
    )
    torch.cuda.synchronize()
    samp_b_s = time.time() - t_samp_b
    peak_vram_b = torch.cuda.max_memory_allocated() / (1024**2)

    del model_b
    _cleanup_vram()

    with torch.inference_mode():
        (img_b,) = vae_dec.decode(vae, lat_b, tile_size=256, overlap=64, temporal_size=16, temporal_overlap=4)
    arr_b = _save_video_outputs(
        img_b,
        f"Test_outputs/hunyuan_acdm_v3{sfx}.webp",
        f"Test_outputs/hunyuan_acdm_v3{sfx}.mp4",
        f"Test_outputs/hunyuan_acdm_v3{sfx}_mid.png",
        fps=args.fps,
    )
    print(f"    Load: {load_b_s:.2f}s | Sample ({args.steps} steps): {samp_b_s:.2f}s ({samp_b_s/args.steps:.2f}s/it) | "
          f"Alloc: {peak_vram_b:.1f} MB | nvidia-smi Peak: {peak_nvml_b:.1f} MB\n", flush=True)

    # Save side-by-side 3-frame strip (start / mid / end) comparing Stock vs ACDM V3
    fa = arr_a.astype(np.float32) / 255.0
    fb = arr_b.astype(np.float32) / 255.0
    mae = float(np.mean(np.abs(fa - fb)))
    mse = float(np.mean((fa - fb) ** 2))
    psnr = 20.0 * np.log10(1.0 / max(np.sqrt(mse), 1e-8))
    cos_sim = float(np.dot(fa.flatten(), fb.flatten()) / (np.linalg.norm(fa.flatten()) * np.linalg.norm(fb.flatten()) + 1e-8))

    idxs = [0, arr_a.shape[0] // 2, arr_a.shape[0] - 1]
    w_i, h_i = arr_a.shape[2], arr_a.shape[1]
    canvas = Image.new("RGB", (w_i * 2 + 12, h_i * len(idxs) + 40), (18, 18, 22))
    for r, f_idx in enumerate(idxs):
        canvas.paste(Image.fromarray(arr_a[f_idx]), (0, 40 + r * h_i))
        canvas.paste(Image.fromarray(arr_b[f_idx]), (w_i + 12, 40 + r * h_i))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 12), f"Stock ComfyUI-GGUF | {samp_a_s:.1f}s | {peak_nvml_a:.0f} MB Peak", fill=(235, 235, 240))
    draw.text((w_i + 24, 12), f"ACDM V3 ({args.profile}, s={eff_slots}) | {samp_b_s:.1f}s ({samp_a_s/samp_b_s:.2f}x) | {peak_nvml_b:.0f} MB | Cos {cos_sim*100:.1f}%", fill=(130, 230, 170))
    canvas.save(f"Test_outputs/hunyuan_frame_comparison{sfx}.png")

    print(">>> [4/4] End-to-End HunyuanVideo 13B Q4_K_S Comparison Summary:")
    print(f"    Stock ComfyUI-GGUF:         {samp_a_s:6.2f}s ({samp_a_s/args.steps:.2f}s/step) | Alloc: {peak_vram_a:7.1f} MB | nvidia-smi Peak: {peak_nvml_a:7.1f} MB")
    print(f"    ACDM V3 Video Offload:      {samp_b_s:6.2f}s ({samp_b_s/args.steps:.2f}s/step) | Alloc: {peak_vram_b:7.1f} MB | nvidia-smi Peak: {peak_nvml_b:7.1f} MB")
    print(f"    Sampling Speedup vs Stock:  {samp_a_s/samp_b_s:.2f}x")
    print(f"    Video Clip Cosine Sim:      {cos_sim*100:.4f}% | PSNR: {psnr:.2f} dB | MAE: {mae:.4f}")
    print("=" * 88)


if __name__ == "__main__":
    main()
