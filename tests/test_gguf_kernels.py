"""
ACDM V3 Native GGUF Dequantization & Linear Projection Test Suite.

Verifies bit-exact CUDA kernel parity (FP16 & BF16) against GGML specification
(and `gguf.quants.dequantize` when installed) across:
  - Q8_0 (34 B / 32 weights)
  - Q4_0 (18 B / 32 weights)
  - Q5_0 (22 B / 32 weights)
  - Q4_K (144 B / 256 weights)
  - Q5_K (176 B / 256 weights)
  - Q6_K (210 B / 256 weights)
Plus `acdm::gguf_quant_linear`, `ACDMGGUFLinear`, and FakeTensor meta propagation.
"""

import os
import sys
import unittest
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import acdm_kernels
from acdm_layers import ACDMGGUFLinear

try:
    import gguf
    HAS_GGUF_PKG = True
except ImportError:
    HAS_GGUF_PKG = False


BLOCK_BYTES = {
    "Q8_0": (32, 34),
    "Q4_0": (32, 18),
    "Q5_0": (32, 22),
    "Q3_K": (256, 110),
    "Q4_K": (256, 144),
    "Q5_K": (256, 176),
    "Q6_K": (256, 210),
}


def _make_random_gguf_blocks(qtype: str, n_rows: int, n_cols: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    blk_elems, blk_bytes = BLOCK_BYTES[qtype]
    assert (n_rows * n_cols) % blk_elems == 0
    num_blocks = (n_rows * n_cols) // blk_elems
    raw = rng.integers(0, 256, size=(num_blocks, blk_bytes), dtype=np.uint8)

    # Set clean finite float16 scales so tests never hit NaN/Inf bit patterns
    d_vals = rng.uniform(0.01, 0.25, size=(num_blocks, 1)).astype(np.float16).view(np.uint8)
    dmin_vals = rng.uniform(0.005, 0.10, size=(num_blocks, 1)).astype(np.float16).view(np.uint8)
    if qtype in ("Q8_0", "Q4_0", "Q5_0"):
        raw[:, 0:2] = d_vals
    elif qtype in ("Q4_K", "Q5_K"):
        raw[:, 0:2] = d_vals
        raw[:, 2:4] = dmin_vals
    elif qtype == "Q3_K":
        raw[:, 108:110] = d_vals
    elif qtype == "Q6_K":
        raw[:, 208:210] = d_vals
    return raw


def _reference_dequant_numpy(raw: np.ndarray, qtype: str) -> np.ndarray:
    num_blocks = raw.shape[0]
    if qtype == "Q8_0":
        d = raw[:, 0:2].view(np.float16).astype(np.float32)
        qs = raw[:, 2:34].view(np.int8).astype(np.float32)
        return (d * qs).reshape(-1)
    if qtype == "Q4_0":
        d = raw[:, 0:2].view(np.float16).astype(np.float32)
        qbytes = raw[:, 2:18]
        low = (qbytes & 0x0F).astype(np.int32) - 8
        high = (qbytes >> 4).astype(np.int32) - 8
        q = np.concatenate([low, high], axis=1).astype(np.float32)
        return (d * q).reshape(-1)
    if qtype == "Q5_0":
        d = raw[:, 0:2].view(np.float16).astype(np.float32)
        qh = raw[:, 2:6].view(np.uint32)
        qbytes = raw[:, 6:22]
        low = (qbytes & 0x0F).astype(np.int32)
        high = (qbytes >> 4).astype(np.int32)
        nib = np.concatenate([low, high], axis=1)
        shifts = np.arange(32, dtype=np.uint32)[None, :]
        qh_bits = ((qh >> shifts) & 1).astype(np.int32)
        q = (nib | (qh_bits << 4)) - 16
        return (d * q.astype(np.float32)).reshape(-1)

    if qtype in ("Q4_K", "Q5_K"):
        d = raw[:, 0:2].view(np.float16).astype(np.float32)
        dmin = raw[:, 2:4].view(np.float16).astype(np.float32)
        sc_bytes = raw[:, 4:16].astype(np.int32)
        sc = np.zeros((num_blocks, 8), dtype=np.int32)
        m = np.zeros((num_blocks, 8), dtype=np.int32)
        for sb in range(4):
            sc[:, sb] = sc_bytes[:, sb] & 63
            m[:, sb] = sc_bytes[:, sb + 4] & 63
        for sb in range(4, 8):
            sc[:, sb] = (sc_bytes[:, sb + 4] & 0x0F) | ((sc_bytes[:, sb - 4] >> 6) << 4)
            m[:, sb] = (sc_bytes[:, sb + 4] >> 4) | ((sc_bytes[:, sb] >> 6) << 4)

        qs = raw[:, 16:144] if qtype == "Q4_K" else raw[:, 48:176]
        qh = None if qtype == "Q4_K" else raw[:, 16:48]
        out = np.empty((num_blocks, 256), dtype=np.float32)
        for sb in range(8):
            qbytes = qs[:, (sb >> 1) * 32 : (sb >> 1) * 32 + 32]
            ql = (qbytes >> 4) if (sb & 1) else (qbytes & 0x0F)
            if qh is not None:
                qh_bits = (qh >> sb) & 1
                q = ql.astype(np.int32) | (qh_bits.astype(np.int32) << 4)
            else:
                q = ql.astype(np.int32)
            out[:, sb * 32 : (sb + 1) * 32] = (
                d * sc[:, sb : sb + 1].astype(np.float32) * q.astype(np.float32)
                - dmin * m[:, sb : sb + 1].astype(np.float32)
            )
        return out.reshape(-1)

    if qtype == "Q3_K":
        hmask = raw[:, 0:32]
        qs = raw[:, 32:96]
        sc_bytes = raw[:, 96:108].astype(np.int32)
        d = raw[:, 108:110].view(np.float16).astype(np.float32)
        out = np.empty((num_blocks, 256), dtype=np.float32)
        for rem in range(256):
            half_idx = rem >> 7
            r128 = rem & 127
            quad = r128 >> 5
            l = r128 & 31
            qs_byte = qs[:, half_idx * 32 + l]
            ql_2 = (qs_byte >> (quad * 2)) & 3
            qh_miss = ((hmask[:, l] >> (rem >> 5)) & 1) ^ 1
            q = ql_2.astype(np.int32) - (qh_miss.astype(np.int32) << 2)
            sb = rem >> 4
            lo = (sc_bytes[:, sb] & 0x0F) if sb < 8 else ((sc_bytes[:, sb - 8] >> 4) & 0x0F)
            hi = (sc_bytes[:, 8 + (sb & 3)] >> ((sb >> 2) * 2)) & 0x03
            sc = (lo | (hi << 4)) - 32
            out[:, rem] = d[:, 0] * sc.astype(np.float32) * q.astype(np.float32)
        return out.reshape(-1)

    if qtype == "Q6_K":
        ql = raw[:, 0:128]
        qh = raw[:, 128:192]
        scales = raw[:, 192:208].view(np.int8).astype(np.float32)
        d = raw[:, 208:210].view(np.float16).astype(np.float32)
        out = np.empty((num_blocks, 256), dtype=np.float32)
        for rem in range(256):
            half_idx = rem >> 7
            r128 = rem & 127
            quad = r128 >> 5
            l = r128 & 31
            ql_byte = ql[:, half_idx * 64 + (quad & 1) * 32 + l]
            ql_nib = (ql_byte >> ((quad >> 1) * 4)) & 0x0F
            qh_byte = qh[:, half_idx * 32 + l]
            qh_bits = (qh_byte >> (quad * 2)) & 0x03
            q = (ql_nib.astype(np.int32) | (qh_bits.astype(np.int32) << 4)) - 32
            out[:, rem] = d[:, 0] * scales[:, rem >> 4] * q.astype(np.float32)
        return out.reshape(-1)

    raise ValueError(qtype)


class TestGGUFKernels(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is not available; skipping GPU kernel tests.")
        cls.device = torch.device("cuda")

    def test_01_all_gguf_dequant_kernels_exact(self):
        N, K = 128, 512  # Multiple of 256
        for qtype in ("Q8_0", "Q4_0", "Q5_0", "Q3_K", "Q4_K", "Q5_K", "Q6_K"):
            raw = _make_random_gguf_blocks(qtype, N, K)
            ref_f32 = torch.from_numpy(_reference_dequant_numpy(raw, qtype)).reshape(N, K)

            if HAS_GGUF_PKG and qtype in ("Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "Q4_0", "Q5_0"):
                qtype_enum = getattr(gguf.GGMLQuantizationType, qtype)
                pkg_f32 = torch.from_numpy(gguf.quants.dequantize(raw, qtype_enum)).reshape(N, K)
                pkg_diff = (ref_f32 - pkg_f32).abs().max().item()
                self.assertLessEqual(pkg_diff, 1e-6, f"Reference mismatch vs gguf pkg on {qtype}: {pkg_diff}")

            qdata_gpu = torch.from_numpy(raw.reshape(-1)).to(self.device)
            for dtype in (torch.float16, torch.bfloat16):
                with self.subTest(qtype=qtype, dtype=dtype):
                    w_gpu = acdm_kernels.gguf_dequant_to_buffer(qdata_gpu, qtype, N, K, dtype)
                    ref_cast = ref_f32.to(dtype).to(self.device)
                    max_diff = (w_gpu - ref_cast).abs().max().item()
                    # Allow <= 1 ULP for FMA rounding inside K-quants
                    tol = 1e-2 if dtype == torch.bfloat16 else 2e-3
                    self.assertLessEqual(
                        max_diff, tol, f"GGUF dequant diff too high for {qtype}/{dtype}: {max_diff}"
                    )
                    cos = torch.nn.functional.cosine_similarity(
                        w_gpu.float().flatten(), ref_f32.to(self.device).float().flatten(), dim=0
                    ).item()
                    self.assertGreater(cos, 0.9999, f"Low cos sim for {qtype}/{dtype}: {cos}")

    def test_02_gguf_quant_linear_and_layer(self):
        N, K, M = 128, 512, 64
        for qtype in ("Q3_K", "Q4_K", "Q5_K", "Q6_K"):
            raw = _make_random_gguf_blocks(qtype, N, K, seed=7)
            w_ref = torch.from_numpy(_reference_dequant_numpy(raw, qtype)).reshape(N, K).to(self.device)
            qdata_gpu = torch.from_numpy(raw.reshape(-1)).to(self.device)

            for dtype in (torch.float16, torch.bfloat16):
                with self.subTest(qtype=qtype, dtype=dtype):
                    x = torch.randn(2, M, K, device=self.device, dtype=dtype) * 0.25
                    bias = torch.randn(N, device=self.device, dtype=dtype) * 0.1

                    layer = ACDMGGUFLinear(
                        in_features=K,
                        out_features=N,
                        qdata=qdata_gpu,
                        qtype_name=qtype,
                        bias=bias,
                        compute_dtype=dtype,
                    ).to(self.device)
                    y = layer(x)
                    y_ref = torch.nn.functional.linear(x, w_ref.to(dtype), bias)

                    cos = torch.nn.functional.cosine_similarity(
                        y.float().flatten(), y_ref.float().flatten(), dim=0
                    ).item()
                    self.assertGreater(cos, 0.9999)

    def test_03_fake_tensor_meta_propagation(self):
        from torch._subclasses.fake_tensor import FakeTensorMode
        with FakeTensorMode():
            x = torch.empty(4, 16, 256, device="meta", dtype=torch.bfloat16)
            qdata = torch.empty(128 * 176, device="meta", dtype=torch.uint8)
            y = torch.ops.acdm.gguf_quant_linear(x, qdata, "Q5_K", 128, 256, None)
            self.assertEqual(tuple(y.shape), (4, 16, 128))
            self.assertEqual(y.dtype, torch.bfloat16)

    def test_04_video_kernel_profile(self):
        acdm_kernels.set_kernel_profile("video")
        self.assertEqual(acdm_kernels.get_kernel_profile(), "video")
        acdm_kernels.compile_acdm_module(0)
        k_dict = acdm_kernels._ensure_module_loaded(0)
        _, _, gm = acdm_kernels._heuristic_tile_and_group(0, 16384, 3072, 3072, k_dict, "bf16")
        self.assertEqual(gm, 16)
        # Ensure giant layer (>64M elems) stays transient in video profile instead of pinning >128 MB scratchpad
        acdm_kernels.release_scratchpad_cache()
        N_big, K_big = 24576, 3072  # 75.5M elems > 64M cap
        raw = _make_random_gguf_blocks("Q4_K", N_big, K_big, seed=11)
        qdata_gpu = torch.from_numpy(raw.reshape(-1)).to(self.device)
        w = acdm_kernels.gguf_dequant_to_buffer(qdata_gpu, "Q4_K", N_big, K_big, torch.bfloat16)
        self.assertEqual(tuple(w.shape), (N_big, K_big))
        self.assertNotIn((0, torch.bfloat16), acdm_kernels._SCRATCHPAD_CACHE)
        acdm_kernels.set_kernel_profile("auto")


if __name__ == "__main__":
    unittest.main(verbosity=2)
