"""
ACDM V3 Kernel Verification Suite (RTX 30-Series Ampere & RTX 40-Series Ada).

Covers:
1. Hardware capability probe & persistent disk PTX cache
2. Block-32 INT8 packing & exact integer round-trip
3. All 4 tile templates (64x64, 128x64, 64x128, 128x128) in FP16 and BF16
4. Standard DiT, Fused QKV, and Fused SwiGLU shapes (FP16 & BF16)
5. Unaligned token boundaries (M = 1, 7, 65, 127, 1027, 4099) & unaligned N (100, 768, 1152) & K=96
6. Multi-dimensional [B, S, K] and 1D [K] activations
7. Bias variations & mixed QKV fusion
8. CPU fallback & meta FakeTensor propagation
9. CUDA Graph capture & replay
10. Shape micro-autotuner
"""

import os
import sys
import unittest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from acdm_packer import pack_acdm_int8_weights, dequantize_delta_int8, unpack_acdm_int8_reference
import acdm_kernels
from acdm_layers import ACDMLinear, ACDMFusedQKVLinear, ACDMFusedGateUpLinear


class TestACDMV3Kernels(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is not available; skipping GPU kernel tests.")
        cls.device = torch.device("cuda")
        print("\n=======================================================")
        print("Starting ACDM V3 Multi-Arch CUDA Kernel Test Suite")
        print("=======================================================")

    def test_01_hardware_probe_and_ptx_cache(self):
        info = acdm_kernels.probe_hardware_capabilities(0)
        print(f"\n[Probe] {info['name']} | {info['arch']} | SMs={info['sm_count']} | "
              f"VRAM={info['total_memory_gb']:.2f} GB | L2={info['l2_cache_mb']:.1f} MB | "
              f"OptInSmem={info['max_optin_smem_kb']:.1f} KB")
        self.assertGreaterEqual(info["major"], 8, "Requires Ampere (sm_80+) or newer")
        acdm_kernels.compile_acdm_module(0)
        cache_dir = acdm_kernels._CACHE_DIR
        ptx_files = [f for f in os.listdir(cache_dir) if f.endswith(".ptx")]
        self.assertGreater(len(ptx_files), 0, "Expected persistent PTX file in .acdm_cache")

    def test_02_int8_packing_bit_exactness(self):
        N, K = 128, 96  # Also verifies K % 32 == 0 without requiring K % 64 == 0
        x_star = torch.randn(N, K, device=self.device, dtype=torch.float16)
        delta_zero = torch.zeros(N, K, device=self.device, dtype=torch.float16)
        x_kn, d_int8, scales = pack_acdm_int8_weights(x_star, delta_zero)
        w_hat = unpack_acdm_int8_reference(x_kn, d_int8, scales)
        self.assertEqual((w_hat - x_star.t()).abs().max().item(), 0.0)

        # Exact integer round-trip across [-127, 127] (each Block-32 group spans [-127, 127] -> scale == 1.0)
        vals = torch.tensor(
            list(range(-16, 15)) + [127],
            dtype=torch.float32,
            device=self.device,
        ).repeat(K // 32)
        delta_int = vals.unsqueeze(0).repeat(N, 1).half()
        x_zero = torch.zeros(N, K, device=self.device, dtype=torch.float16)
        _, d_int8, scales = pack_acdm_int8_weights(x_zero, delta_int)
        deq = dequantize_delta_int8(d_int8, scales)
        self.assertEqual((deq.t() - delta_int).abs().max().item(), 0.0)

    def _run_numerical_check(self, M, K, N, dtype, has_bias=True, force_tile=None):
        x = torch.randn(M, K, device=self.device, dtype=dtype)
        x_star = torch.randn(N, K, device=self.device, dtype=dtype)
        delta = torch.randn(N, K, device=self.device, dtype=dtype) * 0.05
        bias = torch.randn(N, device=self.device, dtype=dtype) if has_bias else None

        x_kn, d_int8, scales = pack_acdm_int8_weights(x_star, delta)
        w_hat_ref = unpack_acdm_int8_reference(x_kn, d_int8, scales)

        ref_out = torch.matmul(x.float(), w_hat_ref.float())
        if bias is not None:
            ref_out += bias.float()
        ref_out = ref_out.to(dtype)

        prev = os.environ.get("ACDM_FORCE_TILE")
        try:
            if force_tile:
                os.environ["ACDM_FORCE_TILE"] = force_tile
            out = torch.ops.acdm.dual_stream_int8_linear(x, x_kn, d_int8, scales, bias)
        finally:
            if prev is None:
                os.environ.pop("ACDM_FORCE_TILE", None)
            else:
                os.environ["ACDM_FORCE_TILE"] = prev

        cos = torch.cosine_similarity(ref_out.float().flatten(), out.float().flatten(), dim=0).item()
        rel_err = (torch.norm(out.float() - ref_out.float()) / torch.norm(ref_out.float())).item()
        max_err = (out.float() - ref_out.float()).abs().max().item()
        return cos, rel_err, max_err

    def test_03_all_tile_configs_fp16_and_bf16(self):
        for dtype in (torch.float16, torch.bfloat16):
            for tile in ("64x64", "128x64", "64x128", "128x128"):
                with self.subTest(dtype=dtype, tile=tile):
                    cos, rel_err, _ = self._run_numerical_check(512, 1024, 1024, dtype, has_bias=True, force_tile=tile)
                    print(f"[Tile {tile} | {dtype}] CosSim: {cos:.6f}, RelErr: {rel_err:.3e}")
                    self.assertGreater(cos, 0.9999)
                    tol = 1.5e-2 if dtype == torch.float16 else 3.0e-2
                    self.assertLess(rel_err, tol)

    def test_04_standard_dit_shapes_fp16_and_bf16(self):
        shapes = [
            ("Linear", 1024, 3072, 3072),
            ("Fused QKV", 1024, 3072, 9216),
            ("Fused SwiGLU", 1024, 3072, 16384),
        ]
        for dtype in (torch.float16, torch.bfloat16):
            tol = 1.5e-2 if dtype == torch.float16 else 3.0e-2
            for name, M, K, N in shapes:
                with self.subTest(dtype=dtype, name=name):
                    cos, rel_err, _ = self._run_numerical_check(M, K, N, dtype, has_bias=True)
                    print(f"[{dtype} {name}] CosSim: {cos:.6f}, RelErr: {rel_err:.3e}")
                    self.assertGreater(cos, 0.9999)
                    self.assertLess(rel_err, tol)

    def test_05_unaligned_boundaries(self):
        for M in (1, 7, 65, 127, 1027, 4099):
            with self.subTest(M=M):
                cos, _, _ = self._run_numerical_check(M, 2048, 2048, torch.float16, has_bias=True)
                self.assertGreater(cos, 0.9999)

        for N in (100, 768, 1152):
            with self.subTest(N=N):
                cos, _, _ = self._run_numerical_check(128, 96, N, torch.float16, has_bias=True)
                self.assertGreater(cos, 0.9999)

    def test_06_multidim_bias_and_fusion(self):
        B, S, K, N = 2, 256, 1024, 1024
        x = torch.randn(B, S, K, device=self.device, dtype=torch.bfloat16)
        x_star = torch.randn(N, K, device=self.device, dtype=torch.bfloat16)
        delta = torch.randn(N, K, device=self.device, dtype=torch.bfloat16) * 0.05
        bias = torch.randn(N, device=self.device, dtype=torch.bfloat16)

        x_kn, d_int8, scales = pack_acdm_int8_weights(x_star, delta)
        layer = ACDMLinear(K, N, x_kn, d_int8, scales, bias)
        out = layer(x)
        self.assertEqual(out.shape, (B, S, N))

        ref_out = layer.to_linear()(x)
        cos = torch.cosine_similarity(ref_out.flatten().float(), out.flatten().float(), dim=0).item()
        self.assertGreater(cos, 0.9999)

        # 1D vector
        x_1d = torch.randn(K, device=self.device, dtype=torch.bfloat16)
        out_1d = layer(x_1d)
        self.assertEqual(out_1d.shape, (N,))

        # Fused QKV & GateUp
        q = nn.Linear(K, N, bias=True, device=self.device, dtype=torch.float16)
        k = nn.Linear(K, N, bias=False, device=self.device, dtype=torch.float16)
        v = nn.Linear(K, N, bias=True, device=self.device, dtype=torch.float16)
        xs = torch.randn(N, K, device=self.device, dtype=torch.float16)
        fused_qkv = ACDMFusedQKVLinear.from_qkv_linears(q, k, v, xs, xs, xs)
        qo, ko, vo = fused_qkv(torch.randn(32, K, device=self.device, dtype=torch.float16))
        self.assertEqual(qo.shape, (32, N))
        self.assertEqual(ko.shape, (32, N))
        self.assertEqual(vo.shape, (32, N))

        gate_up = ACDMFusedGateUpLinear.from_gate_up_linears(q, v, xs, xs)
        g_o, u_o = gate_up(torch.randn(32, K, device=self.device, dtype=torch.float16))
        self.assertEqual(g_o.shape, (32, N))
        self.assertEqual(u_o.shape, (32, N))

    def test_07_cpu_fallback_and_fake_tensor(self):
        M, K, N = 16, 64, 64
        x = torch.randn(M, K, dtype=torch.float32)
        xs = torch.randn(N, K, dtype=torch.float32)
        d = torch.randn(N, K, dtype=torch.float32) * 0.05
        b = torch.randn(N, dtype=torch.float32)

        x_kn, d_int8, scales = pack_acdm_int8_weights(xs, d)
        out = torch.ops.acdm.dual_stream_int8_linear(x, x_kn, d_int8, scales, b)
        ref = torch.matmul(x, unpack_acdm_int8_reference(x_kn, d_int8, scales)) + b
        self.assertLess((ref - out).abs().max().item(), 1e-5)

        xm = torch.empty((4, 128, 2048), device="meta", dtype=torch.bfloat16)
        xsm = torch.empty((2048, 2048), device="meta", dtype=torch.bfloat16)
        dm = torch.empty((2048, 2048), device="meta", dtype=torch.int8)
        sm = torch.empty((2048 // 32, 2048), device="meta", dtype=torch.bfloat16)
        bm = torch.empty((2048,), device="meta", dtype=torch.bfloat16)
        fm = torch.ops.acdm.dual_stream_int8_linear(xm, xsm, dm, sm, bm)
        self.assertEqual(fm.shape, (4, 128, 2048))
        self.assertEqual(fm.device, torch.device("meta"))

    def test_08_cuda_graph_and_autotuner(self):
        M, K, N = 1024, 2048, 2048
        dtype = torch.bfloat16
        x = torch.randn(M, K, device=self.device, dtype=dtype)
        xs = torch.randn(N, K, device=self.device, dtype=dtype)
        d = torch.randn(N, K, device=self.device, dtype=dtype) * 0.05
        b = torch.randn(N, device=self.device, dtype=dtype)

        x_kn, d_int8, scales = pack_acdm_int8_weights(xs, d)
        out_buf = torch.empty((M, N), device=self.device, dtype=dtype)
        winner = acdm_kernels.autotune_shape(x, x_kn, d_int8, scales, b, out_buf, warmup=2, iters=3)
        print(f"\n[Autotune {M}x{K}x{N}] Winner tile={winner[0]}x{winner[1]}, GROUP_M={winner[2]}")
        self.assertIn((winner[0], winner[1]), [(64, 64), (128, 64), (64, 128), (128, 128)])

        layer = ACDMLinear(K, N, x_kn, d_int8, scales, b)
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = layer(x)
        s.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            out_g = layer(x)
        g.replay()
        torch.cuda.synchronize()

        ref_out = layer.to_linear()(x)
        cos = torch.cosine_similarity(ref_out.float().flatten(), out_g.float().flatten(), dim=0).item()
        print(f"[CUDA Graph] Replay Cosine Similarity: {cos:.6f}")
        self.assertGreater(cos, 0.9999)


if __name__ == "__main__":
    unittest.main(verbosity=2)
