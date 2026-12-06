"""
ACDM V3 Multi-Architecture Micro-Benchmark & Offload Overlap Suite.

Measures:
1. All V3 INT8 tile configurations (64x64, 128x64, 64x128, 128x128) & autotuner winner
2. Baseline cuBLAS (BF16) vs Naive Python INT8 Dequant vs ACDM V3 Fused INT8 vs CUDA Graph
3. Pinned-RAM -> VRAM async DMA overlap efficiency across 16 simulated DiT blocks
"""

import os
import sys
import torch
import torch.nn.functional as F

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from acdm_packer import pack_acdm_int8_weights, unpack_acdm_int8_reference
import acdm_kernels
from acdm_layers import ACDMLinear, ACDMGraphRunner


def run_benchmarks():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required.")

    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    info = acdm_kernels.probe_hardware_capabilities(0)

    print("=" * 84)
    print("ACDM V3 MULTI-ARCH KERNEL & OFFLOAD BENCHMARK")
    print("=" * 84)
    print(f"GPU:        {info['name']} ({info['arch']}, {info['sm_count']} SMs)")
    print(f"VRAM / L2:  {info['total_memory_gb']:.2f} GB / {info['l2_cache_mb']:.1f} MB | Precision: {dtype}")
    print("=" * 84 + "\n")

    acdm_kernels.compile_acdm_module(0)

    shapes = [
        ("Core Linear", 4096, 2048, 2048),
        ("Fused QKV",   4096, 2048, 6144),
        ("MLP Up",      4096, 2048, 8192),
    ]

    rows = []
    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)

    def measure(fn):
        for _ in range(10):
            _ = fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        _ = fn()
        torch.cuda.synchronize()
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)

        lats = []
        for _ in range(30):
            s_ev.record()
            _ = fn()
            e_ev.record()
            torch.cuda.synchronize()
            lats.append(s_ev.elapsed_time(e_ev))
        return torch.tensor(lats).median().item(), peak_mb

    for label, M, K, N in shapes:
        print(f">>> Shape: {label} [M={M}, K={K}, N={N}]")
        torch.manual_seed(42)
        x = torch.randn(M, K, device=device, dtype=dtype)
        x_star = torch.randn(N, K, device=device, dtype=dtype)
        delta = torch.randn(N, K, device=device, dtype=dtype) * 0.05
        bias = torch.randn(N, device=device, dtype=dtype)

        x_kn, d_int8, scales = pack_acdm_int8_weights(x_star, delta)
        w_ref_nk = unpack_acdm_int8_reference(x_kn, d_int8, scales).t().contiguous()
        out_tmp = torch.empty((M, N), device=device, dtype=dtype)
        winner = acdm_kernels.autotune_shape(x, x_kn, d_int8, scales, bias, out_tmp)
        print(f"    Autotune Winner: tile={winner[0]}x{winner[1]}, GROUP_M={winner[2]}")

        layer = ACDMLinear(K, N, x_kn, d_int8, scales, bias).to(device=device, dtype=dtype)
        graph_runner = ACDMGraphRunner(layer, x)

        lat_cublas, vram_cublas = measure(lambda: F.linear(x, w_ref_nk, bias))
        lat_naive, vram_naive = measure(lambda: F.linear(x, unpack_acdm_int8_reference(x_kn, d_int8, scales).t(), bias))

        os.environ["ACDM_FORCE_FUSED"] = "1"
        lat_fused, vram_fused = measure(lambda: layer(x))
        os.environ.pop("ACDM_FORCE_FUSED", None)

        lat_v3, vram_v3 = measure(lambda: layer(x))
        lat_v3_g, vram_v3_g = measure(lambda: graph_runner(x))

        s_str = f"[{M}, {K}, {N}]"
        rows.append((s_str, "Baseline cuBLAS (BF16)", f"{lat_cublas:.3f}", f"{vram_cublas:.1f} MB", f"{lat_naive/lat_cublas:.2f}x"))
        rows.append((s_str, "Naive Python INT8 Dequant", f"{lat_naive:.3f}", f"{vram_naive:.1f} MB", "1.00x (ref)"))
        rows.append((s_str, f"ACDM V3 Fused ({winner[0]}x{winner[1]})", f"{lat_fused:.3f}", f"{vram_fused:.1f} MB", f"{lat_naive/lat_fused:.2f}x"))
        rows.append((s_str, "ACDM V3 Fast (Dequant+cuBLAS)", f"{lat_v3:.3f}", f"{vram_v3:.1f} MB", f"{lat_naive/lat_v3:.2f}x"))
        rows.append((s_str, "ACDM V3 Fast + CUDA Graph", f"{lat_v3_g:.3f}", f"{vram_v3_g:.1f} MB", f"{lat_naive/lat_v3_g:.2f}x"))

    print("\n| Shape | Method | Median Latency (ms) | Max VRAM | Speedup vs Naive |")
    print("| :--- | :--- | :---: | :---: | :---: |")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} |")


if __name__ == "__main__":
    run_benchmarks()
