"""
Native CUDA V3 Multi-Architecture Low-Latency Kernel for ACDM (RTX 30-Series & 40-Series).

Executes single-pass dual-stream INT8 residual fused GEMM:
    Y = X * (X* + dequant_int8(delta_int8, delta_scales)) + bias
without intermediate HBM round-trips.

V3 Upgrades:
- Auto-compiles via NVRTC for the detected GPU compute capability (sm_80, sm_86, sm_89)
- Persistent disk PTX cache (.acdm_cache/) for instant warm startups
- Multi-version CUDA Toolkit / PyTorch NVRTC discovery (no hardcoded CUDA paths)
- Hardware-aware multi-tile family (64x64, 128x64, 64x128, 128x128 with BLOCK_K=32)
  allowing 2+ CTAs/SM occupancy on high-SM RTX 30/40-series cards
- Dynamic runtime GROUP_M CTA swizzling for L2 cache locality
- 128-bit uint4 + 64-bit uint2 vectorized loads with alignment guards & cp.async pipelining
- Built-in shape micro-autotuner cached per (GPU, M, N, K, dtype)
"""

import ctypes
import glob
import hashlib
import json
import os
from typing import Dict, Optional, Tuple
import torch

from acdm_packer import unpack_acdm_int8_reference


_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".acdm_cache")
_AUTOTUNE_PATH = os.path.join(_CACHE_DIR, "autotune_v3.json")

_MODULE_CACHE: Dict[str, Tuple[ctypes.c_void_p, Dict[str, Tuple[ctypes.c_void_p, int, int, int, int]]]] = {}
_DEQUANT_KERNELS: Dict[str, Dict[str, ctypes.c_void_p]] = {}
_GGUF_KERNELS: Dict[str, Dict[str, ctypes.c_void_p]] = {}
_SCRATCHPAD_CACHE: Dict[Tuple[int, torch.dtype], torch.Tensor] = {}
_AUTOTUNE_CACHE: Dict[str, Tuple[int, int, int]] = {}
_AUTOTUNE_LOADED = False
_KERNEL_PROFILE = "auto"  # "auto" | "image" | "video"
_NVCUDA = None
_NVRTC = None


def set_kernel_profile(profile: str) -> str:
    """
    Selects execution & memory-headroom profile for CUDA kernels:
      - 'auto':  Adaptive per-shape defaults (balances image & video workloads)
      - 'image': Larger 256 MB scratchpad cap for giant single projections (tproj.1)
      - 'video': 128 MB capped scratchpad for extra 3D attention headroom, TF32 enabled,
                 and L2-swizzled 128x128 GROUP_M=16 heuristics for high token counts (M>=4096).
    """
    global _KERNEL_PROFILE
    norm = profile.lower()
    if norm not in ("auto", "image", "video"):
        raise ValueError(f"Unsupported kernel profile '{profile}', expected 'auto', 'image', or 'video'.")
    _KERNEL_PROFILE = norm
    if norm == "video":
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
        # Trim any oversized scratchpad (>64M elems) to keep 3D attention VRAM free
        for k in list(_SCRATCHPAD_CACHE.keys()):
            if _SCRATCHPAD_CACHE[k].numel() > 64 * 1024 * 1024:
                del _SCRATCHPAD_CACHE[k]
    return _KERNEL_PROFILE


def get_kernel_profile() -> str:
    return _KERNEL_PROFILE


def release_scratchpad_cache() -> None:
    """Frees cached scratchpad tensors (e.g. before 3D Video VAE decoding)."""
    _SCRATCHPAD_CACHE.clear()


CUDA_SRC = r'''
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
using namespace nvcuda;

#define WARP_SIZE 32
#define BLOCK_K 64
#define SKEW 8

__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* glob_ptr) {
    unsigned int smem_addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(smem_addr), "l"(glob_ptr)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

template <typename T>
__device__ __forceinline__ float to_float(T val);

template <>
__device__ __forceinline__ float to_float<half>(half val) {
    return __half2float(val);
}

template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 val) {
    return __bfloat162float(val);
}

template <typename T>
__device__ __forceinline__ T from_float(float val);

template <>
__device__ __forceinline__ half from_float<half>(float val) {
    return __float2half(val);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float val) {
    return __float2bfloat16(val);
}

template <typename T>
struct PairType;

template <>
struct PairType<__nv_bfloat16> {
    using type = __nv_bfloat162;
};

template <>
struct PairType<half> {
    using type = half2;
};

template <typename T>
__device__ __forceinline__ typename PairType<T>::type unpack_int8_fma_pair(
    int d0, int d1,
    typename PairType<T>::type sc,
    typename PairType<T>::type xs
);

template <>
__device__ __forceinline__ half2 unpack_int8_fma_pair<half>(
    int d0, int d1,
    half2 sc,
    half2 xs
) {
    // 1024.0 + (d + 128) is exact in FP16 (10 mantissa bits hold 0..1023)
    const half2 sub1152 = __floats2half2_rn(1152.0f, 1152.0f);
    unsigned int u0 = static_cast<unsigned int>(d0 + 128) & 0xFFu;
    unsigned int u1 = static_cast<unsigned int>(d1 + 128) & 0xFFu;
    unsigned int raw = u0 | (u1 << 16) | 0x64006400u;
    half2 q = __hsub2(*reinterpret_cast<const half2*>(&raw), sub1152);
    return __hfma2(q, sc, xs);
}

template <>
__device__ __forceinline__ __nv_bfloat162 unpack_int8_fma_pair<__nv_bfloat16>(
    int d0, int d1,
    __nv_bfloat162 sc,
    __nv_bfloat162 xs
) {
    __nv_bfloat162 q = __floats2bfloat162_rn(static_cast<float>(d0), static_cast<float>(d1));
    return __hfma2(q, sc, xs);
}

template <typename T, int BLOCK_M, int BLOCK_N>
struct SharedStorageV3 {
    static constexpr int SMEM_STRIDE_A = BLOCK_K + SKEW; // 40
    static constexpr int SMEM_STRIDE_W = BLOCK_N + SKEW; // BLOCK_N + 8
    union {
        struct {
            T A[2][BLOCK_M][SMEM_STRIDE_A];
            T W[2][BLOCK_K][SMEM_STRIDE_W];
        } stages;
        float C[BLOCK_M][SMEM_STRIDE_W];
    };
};

template <typename T, int BLOCK_M, int BLOCK_N, int THREADS>
__device__ __forceinline__ void load_A_tile_async(
    SharedStorageV3<T, BLOCK_M, BLOCK_N>& smem,
    int stage,
    int k_tile,
    const T* __restrict__ A,
    int M, int K,
    int block_m,
    int stride_am, int stride_ak,
    int tid
) {
    constexpr int VECTORS_PER_ROW_A = BLOCK_K / 8; // 4
    constexpr int ROWS_PER_STEP_A = THREADS / VECTORS_PER_ROW_A;
    constexpr int NUM_A_STEPS = BLOCK_M / ROWS_PER_STEP_A;
    int k_start = k_tile * BLOCK_K;

    #pragma unroll
    for (int step = 0; step < NUM_A_STEPS; ++step) {
        int r = (step * ROWS_PER_STEP_A) + (tid / VECTORS_PER_ROW_A);
        int c = (tid % VECTORS_PER_ROW_A) * 8;
        int gm = block_m + r;
        int gk = k_start + c;
        const T* a_ptr = &A[gm * stride_am + gk * stride_ak];

        if (gm < M && (gk + 7) < K && (((size_t)a_ptr & 15) == 0)) {
            cp_async_16(&smem.stages.A[stage][r][c], a_ptr);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                smem.stages.A[stage][r][c + i] = (gm < M && (gk + i) < K)
                    ? A[gm * stride_am + (gk + i) * stride_ak]
                    : from_float<T>(0.0f);
            }
        }
    }
}

template <typename T, int BLOCK_M, int BLOCK_N, int THREADS>
__device__ __forceinline__ void load_X_star_tile_async(
    SharedStorageV3<T, BLOCK_M, BLOCK_N>& smem,
    int stage,
    int k_tile,
    const T* __restrict__ X_star,
    int N, int K,
    int block_n,
    int stride_xk, int stride_xn,
    int tid
) {
    constexpr int VECTORS_PER_ROW_W = BLOCK_N / 8;
    constexpr int ROWS_PER_STEP_W = THREADS / VECTORS_PER_ROW_W;
    constexpr int NUM_CHUNKS = BLOCK_K / ROWS_PER_STEP_W;
    int k_start = k_tile * BLOCK_K;

    #pragma unroll
    for (int step = 0; step < NUM_CHUNKS; ++step) {
        int r = (step * ROWS_PER_STEP_W) + (tid / VECTORS_PER_ROW_W);
        int c = (tid % VECTORS_PER_ROW_W) * 8;
        int gk = k_start + r;
        int gn = block_n + c;
        const T* xs_ptr = &X_star[gk * stride_xk + gn * stride_xn];

        if (gk < K && (gn + 7) < N && (stride_xn == 1) && (((size_t)xs_ptr & 15) == 0)) {
            cp_async_16(&smem.stages.W[stage][r][c], xs_ptr);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                smem.stages.W[stage][r][c + i] = (gk < K && (gn + i) < N)
                    ? X_star[gk * stride_xk + (gn + i) * stride_xn]
                    : from_float<T>(0.0f);
            }
        }
    }
}

template <typename T, int BLOCK_M, int BLOCK_N, int THREADS>
__device__ __forceinline__ void apply_delta_int8_to_W(
    SharedStorageV3<T, BLOCK_M, BLOCK_N>& smem,
    int stage,
    int k_tile,
    const signed char* __restrict__ delta_int8,
    const T* __restrict__ delta_scales,
    int N, int K,
    int block_n,
    int stride_dk, int stride_dn,
    int stride_sk, int stride_sn,
    int tid
) {
    using T2 = typename PairType<T>::type;
    constexpr int VECTORS_PER_ROW_W = BLOCK_N / 8;
    constexpr int ROWS_PER_STEP_W = THREADS / VECTORS_PER_ROW_W;
    constexpr int NUM_CHUNKS = BLOCK_K / ROWS_PER_STEP_W;
    int k_start = k_tile * BLOCK_K;
    int k_start_div32 = k_tile << 1;

    #pragma unroll
    for (int step = 0; step < NUM_CHUNKS; ++step) {
        int r = (step * ROWS_PER_STEP_W) + (tid / VECTORS_PER_ROW_W);
        int c = (tid % VECTORS_PER_ROW_W) * 8;
        int gk = k_start + r;
        int gn = block_n + c;
        int gk_scale = k_start_div32 + (r >> 5);

        const void* sc_ptr = (gk_scale < ((K + 31) / 32) && gn < N) ? &delta_scales[gk_scale * stride_sk + gn * stride_sn] : nullptr;
        const void* di_ptr = (gk < K && gn < N) ? &delta_int8[gk * stride_dk + gn * stride_dn] : nullptr;

        bool can_vectorize = (gk < K) && ((gn + 7) < N) &&
                             (((size_t)sc_ptr & 15) == 0) &&
                             (((size_t)di_ptr & 7) == 0) &&
                             (stride_sn == 1) && (stride_dn == 1);

        if (can_vectorize) {
            uint4 xs_raw = *reinterpret_cast<const uint4*>(&smem.stages.W[stage][r][c]);
            uint4 sc_raw = *reinterpret_cast<const uint4*>(sc_ptr);
            uint2 di_raw = *reinterpret_cast<const uint2*>(di_ptr);

            int d0 = static_cast<int>(static_cast<signed char>(di_raw.x & 0xFF));
            int d1 = static_cast<int>(static_cast<signed char>((di_raw.x >> 8) & 0xFF));
            int d2 = static_cast<int>(static_cast<signed char>((di_raw.x >> 16) & 0xFF));
            int d3 = static_cast<int>(static_cast<signed char>((di_raw.x >> 24) & 0xFF));

            int d4 = static_cast<int>(static_cast<signed char>(di_raw.y & 0xFF));
            int d5 = static_cast<int>(static_cast<signed char>((di_raw.y >> 8) & 0xFF));
            int d6 = static_cast<int>(static_cast<signed char>((di_raw.y >> 16) & 0xFF));
            int d7 = static_cast<int>(static_cast<signed char>((di_raw.y >> 24) & 0xFF));

            auto w01 = unpack_int8_fma_pair<T>(d0, d1, *reinterpret_cast<const T2*>(&sc_raw.x), *reinterpret_cast<const T2*>(&xs_raw.x));
            auto w23 = unpack_int8_fma_pair<T>(d2, d3, *reinterpret_cast<const T2*>(&sc_raw.y), *reinterpret_cast<const T2*>(&xs_raw.y));
            auto w45 = unpack_int8_fma_pair<T>(d4, d5, *reinterpret_cast<const T2*>(&sc_raw.z), *reinterpret_cast<const T2*>(&xs_raw.z));
            auto w67 = unpack_int8_fma_pair<T>(d6, d7, *reinterpret_cast<const T2*>(&sc_raw.w), *reinterpret_cast<const T2*>(&xs_raw.w));

            uint4 out_w = make_uint4(
                *reinterpret_cast<unsigned int*>(&w01),
                *reinterpret_cast<unsigned int*>(&w23),
                *reinterpret_cast<unsigned int*>(&w45),
                *reinterpret_cast<unsigned int*>(&w67)
            );
            *reinterpret_cast<uint4*>(&smem.stages.W[stage][r][c]) = out_w;
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int col = c + i;
                int g_col = gn + i;
                if (gk < K && g_col < N) {
                    float d = static_cast<float>(delta_int8[gk * stride_dk + g_col * stride_dn]);
                    float sc = to_float(delta_scales[(gk / 32) * stride_sk + g_col * stride_sn]);
                    float xs = to_float(smem.stages.W[stage][r][col]);
                    smem.stages.W[stage][r][col] = from_float<T>(fmaf(d, sc, xs));
                }
            }
        }
    }
}

template <typename T, int BLOCK_M, int BLOCK_N, int THREADS>
__device__ void acdm_wmma_gemm_v3_impl(
    const T* __restrict__ A,
    const T* __restrict__ X_star,
    const signed char* __restrict__ delta_int8,
    const T* __restrict__ delta_scales,
    const T* __restrict__ bias,
    T* __restrict__ C,
    int M, int N, int K,
    int stride_am, int stride_ak,
    int stride_xk, int stride_xn,
    int stride_dk, int stride_dn,
    int stride_sk, int stride_sn,
    int stride_cm, int stride_cn,
    int has_bias,
    int group_m
) {
    extern __shared__ char smem_raw[];
    SharedStorageV3<T, BLOCK_M, BLOCK_N>& smem = *reinterpret_cast<SharedStorageV3<T, BLOCK_M, BLOCK_N>*>(smem_raw);

    int pid = blockIdx.x;
    int num_pid_m = (M + BLOCK_M - 1) / BLOCK_M;
    int num_pid_n = (N + BLOCK_N - 1) / BLOCK_N;
    int eff_group_m = max(1, group_m);
    int num_pid_in_group = eff_group_m * num_pid_n;
    int group_id = pid / num_pid_in_group;
    int first_pid_m = group_id * eff_group_m;
    int group_size_m = min(num_pid_m - first_pid_m, eff_group_m);
    int pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m);
    int pid_n = (pid % num_pid_in_group) / group_size_m;

    int block_m = pid_m * BLOCK_M;
    int block_n = pid_n * BLOCK_N;

    int tid = threadIdx.x;
    int warp_id = tid / WARP_SIZE;

    constexpr int WARPS_N = BLOCK_N / 32;
    int warp_m = (warp_id / WARPS_N) * 32;
    int warp_n = (warp_id % WARPS_N) * 32;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::fill_fragment(c_frag[i][j], 0.0f);
        }
    }

    int num_k_tiles = (K + BLOCK_K - 1) / BLOCK_K;

    // PROLOGUE
    load_A_tile_async<T, BLOCK_M, BLOCK_N, THREADS>(
        smem, 0, 0, A, M, K, block_m, stride_am, stride_ak, tid
    );
    load_X_star_tile_async<T, BLOCK_M, BLOCK_N, THREADS>(
        smem, 0, 0, X_star, N, K, block_n, stride_xk, stride_xn, tid
    );
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();

    apply_delta_int8_to_W<T, BLOCK_M, BLOCK_N, THREADS>(
        smem, 0, 0, delta_int8, delta_scales, N, K,
        block_n, stride_dk, stride_dn, stride_sk, stride_sn, tid
    );
    __syncthreads();

    // MAINLOOP
    int stage = 0;
    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        int next_stage = stage ^ 1;
        int next_k_tile = k_tile + 1;

        if (next_k_tile < num_k_tiles) {
            load_A_tile_async<T, BLOCK_M, BLOCK_N, THREADS>(
                smem, next_stage, next_k_tile, A, M, K, block_m, stride_am, stride_ak, tid
            );
            load_X_star_tile_async<T, BLOCK_M, BLOCK_N, THREADS>(
                smem, next_stage, next_k_tile, X_star, N, K, block_n, stride_xk, stride_xn, tid
            );
            cp_async_commit();
        }

        #pragma unroll
        for (int k_sub = 0; k_sub < BLOCK_K; k_sub += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> a_frag[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::row_major> b_frag[2];

            wmma::load_matrix_sync(a_frag[0], &smem.stages.A[stage][warp_m + 0][k_sub], SharedStorageV3<T, BLOCK_M, BLOCK_N>::SMEM_STRIDE_A);
            wmma::load_matrix_sync(a_frag[1], &smem.stages.A[stage][warp_m + 16][k_sub], SharedStorageV3<T, BLOCK_M, BLOCK_N>::SMEM_STRIDE_A);

            wmma::load_matrix_sync(b_frag[0], &smem.stages.W[stage][k_sub][warp_n + 0], SharedStorageV3<T, BLOCK_M, BLOCK_N>::SMEM_STRIDE_W);
            wmma::load_matrix_sync(b_frag[1], &smem.stages.W[stage][k_sub][warp_n + 16], SharedStorageV3<T, BLOCK_M, BLOCK_N>::SMEM_STRIDE_W);

            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
                }
            }
        }

        if (next_k_tile < num_k_tiles) {
            cp_async_wait_all();
            __syncthreads();
            apply_delta_int8_to_W<T, BLOCK_M, BLOCK_N, THREADS>(
                smem, next_stage, next_k_tile, delta_int8, delta_scales, N, K,
                block_n, stride_dk, stride_dn, stride_sk, stride_sn, tid
            );
            __syncthreads();
        }

        stage = next_stage;
    }

    // EPILOGUE
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(
                &smem.C[warp_m + i * 16][warp_n + j * 16],
                c_frag[i][j],
                SharedStorageV3<T, BLOCK_M, BLOCK_N>::SMEM_STRIDE_W,
                wmma::mem_row_major
            );
        }
    }

    __syncthreads();

    constexpr int NUM_C_STEPS = (BLOCK_M * BLOCK_N) / THREADS;
    #pragma unroll
    for (int step = 0; step < NUM_C_STEPS; ++step) {
        int elem_idx = step * THREADS + tid;
        int r = elem_idx / BLOCK_N;
        int c = elem_idx % BLOCK_N;
        int gm = block_m + r;
        int gn = block_n + c;
        if (gm < M && gn < N) {
            float val = smem.C[r][c];
            if (has_bias) {
                val += to_float(bias[gn]);
            }
            C[gm * stride_cm + gn * stride_cn] = from_float<T>(val);
        }
    }
}

#define DECLARE_ACDM_V3_KERNEL(KNAME, T, BM, BN, TH) \
extern "C" __global__ __launch_bounds__(TH, 1) void KNAME( \
    const T* __restrict__ A, \
    const T* __restrict__ X_star, \
    const signed char* __restrict__ delta_int8, \
    const T* __restrict__ delta_scales, \
    const T* __restrict__ bias, \
    T* __restrict__ C, \
    int M, int N, int K, \
    int stride_am, int stride_ak, \
    int stride_xk, int stride_xn, \
    int stride_dk, int stride_dn, \
    int stride_sk, int stride_sn, \
    int stride_cm, int stride_cn, \
    int has_bias, \
    int group_m \
) { \
    acdm_wmma_gemm_v3_impl<T, BM, BN, TH>( \
        A, X_star, delta_int8, delta_scales, bias, C, \
        M, N, K, \
        stride_am, stride_ak, \
        stride_xk, stride_xn, \
        stride_dk, stride_dn, \
        stride_sk, stride_sn, \
        stride_cm, stride_cn, \
        has_bias, group_m \
    ); \
}

DECLARE_ACDM_V3_KERNEL(acdm_v3_fp16_m64_n64,   half,          64,  64,  128)
DECLARE_ACDM_V3_KERNEL(acdm_v3_fp16_m128_n64,  half,          128, 64,  256)
DECLARE_ACDM_V3_KERNEL(acdm_v3_fp16_m64_n128,  half,          64,  128, 256)
DECLARE_ACDM_V3_KERNEL(acdm_v3_fp16_m128_n128, half,          128, 128, 512)

DECLARE_ACDM_V3_KERNEL(acdm_v3_bf16_m64_n64,   __nv_bfloat16, 64,  64,  128)
DECLARE_ACDM_V3_KERNEL(acdm_v3_bf16_m128_n64,  __nv_bfloat16, 128, 64,  256)
DECLARE_ACDM_V3_KERNEL(acdm_v3_bf16_m64_n128,  __nv_bfloat16, 64,  128, 256)
DECLARE_ACDM_V3_KERNEL(acdm_v3_bf16_m128_n128, __nv_bfloat16, 128, 128, 512)

template <typename T>
__device__ void acdm_dequant_add_impl(
    const T* __restrict__ X_star,
    const signed char* __restrict__ delta_int8,
    const T* __restrict__ delta_scales,
    T* __restrict__ W_out,
    int K, int N
) {
    using T2 = typename PairType<T>::type;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int vec_n = N >> 3; // N / 8 (if N % 8 == 0)
    bool aligned_all = ((N & 7) == 0) &&
                       (((size_t)X_star & 15) == 0) &&
                       (((size_t)delta_scales & 15) == 0) &&
                       (((size_t)delta_int8 & 7) == 0) &&
                       (((size_t)W_out & 15) == 0);

    if (aligned_all) {
        int total_vecs = K * vec_n;
        if (tid >= total_vecs) return;
        int k = tid / vec_n;
        int vn = tid % vec_n;
        int n = vn << 3;
        int k_scale = k >> 5;

        uint4 xs_raw = *reinterpret_cast<const uint4*>(&X_star[k * N + n]);
        uint4 sc_raw = *reinterpret_cast<const uint4*>(&delta_scales[k_scale * N + n]);
        uint2 di_raw = *reinterpret_cast<const uint2*>(&delta_int8[k * N + n]);

        int d0 = static_cast<int>(static_cast<signed char>(di_raw.x & 0xFF));
        int d1 = static_cast<int>(static_cast<signed char>((di_raw.x >> 8) & 0xFF));
        int d2 = static_cast<int>(static_cast<signed char>((di_raw.x >> 16) & 0xFF));
        int d3 = static_cast<int>(static_cast<signed char>((di_raw.x >> 24) & 0xFF));

        int d4 = static_cast<int>(static_cast<signed char>(di_raw.y & 0xFF));
        int d5 = static_cast<int>(static_cast<signed char>((di_raw.y >> 8) & 0xFF));
        int d6 = static_cast<int>(static_cast<signed char>((di_raw.y >> 16) & 0xFF));
        int d7 = static_cast<int>(static_cast<signed char>((di_raw.y >> 24) & 0xFF));

        auto w01 = unpack_int8_fma_pair<T>(d0, d1, *reinterpret_cast<const T2*>(&sc_raw.x), *reinterpret_cast<const T2*>(&xs_raw.x));
        auto w23 = unpack_int8_fma_pair<T>(d2, d3, *reinterpret_cast<const T2*>(&sc_raw.y), *reinterpret_cast<const T2*>(&xs_raw.y));
        auto w45 = unpack_int8_fma_pair<T>(d4, d5, *reinterpret_cast<const T2*>(&sc_raw.z), *reinterpret_cast<const T2*>(&xs_raw.z));
        auto w67 = unpack_int8_fma_pair<T>(d6, d7, *reinterpret_cast<const T2*>(&sc_raw.w), *reinterpret_cast<const T2*>(&xs_raw.w));

        *reinterpret_cast<uint4*>(&W_out[k * N + n]) = make_uint4(
            *reinterpret_cast<unsigned int*>(&w01),
            *reinterpret_cast<unsigned int*>(&w23),
            *reinterpret_cast<unsigned int*>(&w45),
            *reinterpret_cast<unsigned int*>(&w67)
        );
    } else {
        int total = K * N;
        for (int idx = tid; idx < total; idx += gridDim.x * blockDim.x) {
            int k = idx / N;
            int n = idx % N;
            float d = static_cast<float>(delta_int8[idx]);
            float sc = to_float(delta_scales[(k >> 5) * N + n]);
            float xs = to_float(X_star[idx]);
            W_out[idx] = from_float<T>(fmaf(d, sc, xs));
        }
    }
}

extern "C" __global__ void acdm_v3_dequant_add_fp16(
    const half* __restrict__ X_star,
    const signed char* __restrict__ delta_int8,
    const half* __restrict__ delta_scales,
    half* __restrict__ W_out,
    int K, int N
) {
    acdm_dequant_add_impl<half>(X_star, delta_int8, delta_scales, W_out, K, N);
}

extern "C" __global__ void acdm_v3_dequant_add_bf16(
    const __nv_bfloat16* __restrict__ X_star,
    const signed char* __restrict__ delta_int8,
    const __nv_bfloat16* __restrict__ delta_scales,
    __nv_bfloat16* __restrict__ W_out,
    int K, int N
) {
    acdm_dequant_add_impl<__nv_bfloat16>(X_star, delta_int8, delta_scales, W_out, K, N);
}

// =====================================================================
// Native GGUF Dequantization Kernels (Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K)
// =====================================================================

__device__ __forceinline__ float load_f16_unaligned(const unsigned char* p) {
    unsigned short bits = static_cast<unsigned short>(p[0]) | (static_cast<unsigned short>(p[1]) << 8);
    return __half2float(*reinterpret_cast<const half*>(&bits));
}

__device__ __forceinline__ void decode_k_scale_min(const unsigned char* scales, int sb, int& sc, int& m) {
    if (sb < 4) {
        sc = scales[sb] & 63;
        m = scales[sb + 4] & 63;
    } else {
        sc = (scales[sb + 4] & 0x0F) | ((scales[sb - 4] >> 6) << 4);
        m = (scales[sb + 4] >> 4) | ((scales[sb] >> 6) << 4);
    }
}

template <typename T>
__device__ void gguf_dequant_q8_0_impl(const unsigned char* __restrict__ qdata, T* __restrict__ W_out, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = idx >> 5;
    int l = idx & 31;
    const unsigned char* blk = qdata + static_cast<size_t>(b) * 34;
    float d = load_f16_unaligned(blk);
    int q = static_cast<int>(reinterpret_cast<const signed char*>(blk + 2)[l]);
    W_out[idx] = from_float<T>(d * static_cast<float>(q));
}

template <typename T>
__device__ void gguf_dequant_q4_0_impl(const unsigned char* __restrict__ qdata, T* __restrict__ W_out, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = idx >> 5;
    int l = idx & 31;
    const unsigned char* blk = qdata + static_cast<size_t>(b) * 18;
    float d = load_f16_unaligned(blk);
    unsigned char qbyte = blk[2 + (l & 15)];
    int nib = (l < 16) ? (qbyte & 0x0F) : (qbyte >> 4);
    W_out[idx] = from_float<T>(d * static_cast<float>(nib - 8));
}

template <typename T>
__device__ void gguf_dequant_q5_0_impl(const unsigned char* __restrict__ qdata, T* __restrict__ W_out, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = idx >> 5;
    int l = idx & 31;
    const unsigned char* blk = qdata + static_cast<size_t>(b) * 22;
    float d = load_f16_unaligned(blk);
    unsigned int qh = static_cast<unsigned int>(blk[2]) |
                      (static_cast<unsigned int>(blk[3]) << 8) |
                      (static_cast<unsigned int>(blk[4]) << 16) |
                      (static_cast<unsigned int>(blk[5]) << 24);
    unsigned char qbyte = blk[6 + (l & 15)];
    int ql = (l < 16) ? (qbyte & 0x0F) : (qbyte >> 4);
    int qh_bit = (qh >> l) & 1;
    int q = (ql | (qh_bit << 4)) - 16;
    W_out[idx] = from_float<T>(d * static_cast<float>(q));
}

template <typename T>
__device__ void gguf_dequant_q4_k_impl(const unsigned char* __restrict__ qdata, T* __restrict__ W_out, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = idx >> 8;
    int rem = idx & 255;
    const unsigned char* blk = qdata + static_cast<size_t>(b) * 144;
    float d = load_f16_unaligned(blk);
    float dmin = load_f16_unaligned(blk + 2);
    const unsigned char* scales = blk + 4;
    const unsigned char* qs = blk + 16;

    int sb = rem >> 5;
    int l = rem & 31;
    unsigned char qbyte = qs[(sb >> 1) * 32 + l];
    int q = (sb & 1) ? (qbyte >> 4) : (qbyte & 0x0F);

    int sc, m;
    decode_k_scale_min(scales, sb, sc, m);
    W_out[idx] = from_float<T>(d * static_cast<float>(sc) * static_cast<float>(q) - dmin * static_cast<float>(m));
}

template <typename T>
__device__ void gguf_dequant_q5_k_impl(const unsigned char* __restrict__ qdata, T* __restrict__ W_out, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = idx >> 8;
    int rem = idx & 255;
    const unsigned char* blk = qdata + static_cast<size_t>(b) * 176;
    float d = load_f16_unaligned(blk);
    float dmin = load_f16_unaligned(blk + 2);
    const unsigned char* scales = blk + 4;
    const unsigned char* qh = blk + 16;
    const unsigned char* qs = blk + 48;

    int sb = rem >> 5;
    int l = rem & 31;
    unsigned char qbyte = qs[(sb >> 1) * 32 + l];
    int ql = (sb & 1) ? (qbyte >> 4) : (qbyte & 0x0F);
    int qh_bit = (qh[l] >> sb) & 1;
    int q = ql | (qh_bit << 4);

    int sc, m;
    decode_k_scale_min(scales, sb, sc, m);
    W_out[idx] = from_float<T>(d * static_cast<float>(sc) * static_cast<float>(q) - dmin * static_cast<float>(m));
}

template <typename T>
__device__ void gguf_dequant_q6_k_impl(const unsigned char* __restrict__ qdata, T* __restrict__ W_out, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = idx >> 8;
    int rem = idx & 255;
    const unsigned char* blk = qdata + static_cast<size_t>(b) * 210;
    const unsigned char* ql = blk;
    const unsigned char* qh = blk + 128;
    const signed char* scales = reinterpret_cast<const signed char*>(blk + 192);
    float d = load_f16_unaligned(blk + 208);

    int half_idx = rem >> 7;
    int r128 = rem & 127;
    int quad = r128 >> 5;
    int l = r128 & 31;

    unsigned char ql_byte = ql[half_idx * 64 + (quad & 1) * 32 + l];
    int ql_nib = (ql_byte >> ((quad >> 1) * 4)) & 0x0F;
    unsigned char qh_byte = qh[half_idx * 32 + l];
    int qh_bits = (qh_byte >> (quad * 2)) & 0x03;
    int q = (ql_nib | (qh_bits << 4)) - 32;
    float sc = d * static_cast<float>(scales[rem >> 4]);
    W_out[idx] = from_float<T>(sc * static_cast<float>(q));
}

template <typename T>
__device__ void gguf_dequant_q3_k_impl(const unsigned char* __restrict__ qdata, T* __restrict__ W_out, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = idx >> 8;
    int rem = idx & 255;
    const unsigned char* blk = qdata + static_cast<size_t>(b) * 110;
    const unsigned char* hmask = blk;
    const unsigned char* qs = blk + 32;
    const unsigned char* scales = blk + 96;
    float d = load_f16_unaligned(blk + 108);

    int half_idx = rem >> 7;
    int r128 = rem & 127;
    int quad = r128 >> 5;
    int l = r128 & 31;

    unsigned char qs_byte = qs[half_idx * 32 + l];
    int ql_2 = (qs_byte >> (quad * 2)) & 3;
    int qh_miss = ((hmask[l] >> (rem >> 5)) & 1) ^ 1;
    int q = ql_2 - (qh_miss << 2);

    int sb = rem >> 4;
    int lo = (sb < 8) ? (scales[sb] & 0x0F) : ((scales[sb - 8] >> 4) & 0x0F);
    int hi = (scales[8 + (sb & 3)] >> ((sb >> 2) * 2)) & 0x03;
    int sc = (lo | (hi << 4)) - 32;
    W_out[idx] = from_float<T>(d * static_cast<float>(sc) * static_cast<float>(q));
}

#define DECLARE_GGUF_DEQUANT(NAME, IMPL, T) \
extern "C" __global__ void NAME(const unsigned char* __restrict__ qdata, T* __restrict__ W_out, int total) { \
    IMPL<T>(qdata, W_out, total); \
}

DECLARE_GGUF_DEQUANT(gguf_dequant_q8_0_fp16, gguf_dequant_q8_0_impl, half)
DECLARE_GGUF_DEQUANT(gguf_dequant_q8_0_bf16, gguf_dequant_q8_0_impl, __nv_bfloat16)
DECLARE_GGUF_DEQUANT(gguf_dequant_q4_0_fp16, gguf_dequant_q4_0_impl, half)
DECLARE_GGUF_DEQUANT(gguf_dequant_q4_0_bf16, gguf_dequant_q4_0_impl, __nv_bfloat16)
DECLARE_GGUF_DEQUANT(gguf_dequant_q5_0_fp16, gguf_dequant_q5_0_impl, half)
DECLARE_GGUF_DEQUANT(gguf_dequant_q5_0_bf16, gguf_dequant_q5_0_impl, __nv_bfloat16)
DECLARE_GGUF_DEQUANT(gguf_dequant_q3_k_fp16, gguf_dequant_q3_k_impl, half)
DECLARE_GGUF_DEQUANT(gguf_dequant_q3_k_bf16, gguf_dequant_q3_k_impl, __nv_bfloat16)
DECLARE_GGUF_DEQUANT(gguf_dequant_q4_k_fp16, gguf_dequant_q4_k_impl, half)
DECLARE_GGUF_DEQUANT(gguf_dequant_q4_k_bf16, gguf_dequant_q4_k_impl, __nv_bfloat16)
DECLARE_GGUF_DEQUANT(gguf_dequant_q5_k_fp16, gguf_dequant_q5_k_impl, half)
DECLARE_GGUF_DEQUANT(gguf_dequant_q5_k_bf16, gguf_dequant_q5_k_impl, __nv_bfloat16)
DECLARE_GGUF_DEQUANT(gguf_dequant_q6_k_fp16, gguf_dequant_q6_k_impl, half)
DECLARE_GGUF_DEQUANT(gguf_dequant_q6_k_bf16, gguf_dequant_q6_k_impl, __nv_bfloat16)
'''


TILE_CONFIGS = (
    # (block_m, block_n, threads, smem_bytes) for BLOCK_K=64
    (64,  64,  128, 36864),
    (128, 64,  256, 55296),
    (64,  128, 256, 53248),
    (128, 128, 512, 71680),
)


def _get_cuda_driver():
    global _NVCUDA
    if _NVCUDA is None:
        try:
            _NVCUDA = ctypes.WinDLL("nvcuda.dll")
        except OSError:
            _NVCUDA = ctypes.CDLL("libcuda.so")
        res = _NVCUDA.cuInit(0)
        if res != 0:
            raise RuntimeError(f"cuInit(0) failed with error code {res}")
    return _NVCUDA


def _find_cuda_toolkits():
    roots = []
    env_path = os.environ.get("CUDA_PATH")
    if env_path and os.path.exists(env_path):
        roots.append(env_path)
    for pattern in (
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*",
        "/usr/local/cuda*",
        "/opt/cuda*",
    ):
        for p in sorted(glob.glob(pattern), reverse=True):
            if os.path.isdir(p) and p not in roots:
                roots.append(p)
    return roots


def _get_nvrtc():
    global _NVRTC
    if _NVRTC is not None:
        return _NVRTC

    torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    candidates = []
    for pat in ("nvrtc64_*.dll", "nvrtc*.dll", "libnvrtc.so*"):
        candidates.extend(sorted(glob.glob(os.path.join(torch_lib, pat)), reverse=True))

    if not candidates:
        for root in _find_cuda_toolkits():
            for sub in ("bin", "lib64", "lib"):
                for pat in ("nvrtc64_*.dll", "libnvrtc.so*"):
                    candidates.extend(sorted(glob.glob(os.path.join(root, sub, pat)), reverse=True))

    if not candidates:
        raise FileNotFoundError("Could not locate NVRTC shared library in PyTorch or system CUDA toolkits.")
    _NVRTC = ctypes.CDLL(candidates[0])
    return _NVRTC


def _get_cuda_include() -> str:
    for root in _find_cuda_toolkits():
        inc = os.path.join(root, "include")
        if os.path.exists(os.path.join(inc, "cuda_fp16.h")):
            return inc
    # Check torch include / nvidia pip packages as fallback
    torch_inc = os.path.join(os.path.dirname(torch.__file__), "include")
    if os.path.exists(os.path.join(torch_inc, "cuda_fp16.h")):
        return torch_inc
    site_pkgs = os.path.dirname(os.path.dirname(torch.__file__))
    for inc in glob.glob(os.path.join(site_pkgs, "nvidia", "*", "include")):
        if os.path.exists(os.path.join(inc, "cuda_fp16.h")):
            return inc
    raise FileNotFoundError("Could not locate CUDA headers (cuda_fp16.h / cuda_bf16.h / mma.h).")


def _get_max_optin_smem(device_idx: int) -> int:
    nvcuda = _get_cuda_driver()
    dev = ctypes.c_int()
    if nvcuda.cuDeviceGet(ctypes.byref(dev), device_idx) != 0:
        return 49152
    val = ctypes.c_int()
    # CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97
    if nvcuda.cuDeviceGetAttribute(ctypes.byref(val), 97, dev) == 0 and val.value > 0:
        return val.value
    return 49152


def _src_hash() -> str:
    return hashlib.sha256(CUDA_SRC.encode("utf-8")).hexdigest()[:16]


def _compile_or_load_ptx(arch_key: str) -> bytes:
    os.makedirs(_CACHE_DIR, exist_ok=True)
    ptx_path = os.path.join(_CACHE_DIR, f"acdm_v3_{arch_key}_{_src_hash()}.ptx")
    if os.path.exists(ptx_path):
        with open(ptx_path, "rb") as f:
            data = f.read()
        if data:
            return data

    nvrtc = _get_nvrtc()
    cuda_include = _get_cuda_include()

    prog = ctypes.c_void_p()
    res = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), CUDA_SRC.encode("utf-8"), b"acdm_v3_wmma.cu", 0, None, None)
    if res != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed with error code {res}")

    opts = [
        f"--gpu-architecture={arch_key}".encode("utf-8"),
        f"-I{cuda_include}".encode("utf-8"),
        b"-use_fast_math",
        b"-default-device",
    ]
    opts_arr = (ctypes.c_char_p * len(opts))(*opts)
    res = nvrtc.nvrtcCompileProgram(prog, len(opts), opts_arr)
    if res != 0:
        log_size = ctypes.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
        log_buf = ctypes.create_string_buffer(log_size.value)
        nvrtc.nvrtcGetProgramLog(prog, log_buf)
        raise RuntimeError(f"NVRTC compilation failed for {arch_key}:\n{log_buf.value.decode('utf-8', errors='replace')}")

    ptx_size = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_size))
    ptx_buf = ctypes.create_string_buffer(ptx_size.value)
    nvrtc.nvrtcGetPTX(prog, ptx_buf)
    ptx_bytes = ptx_buf.raw

    # Persist to disk cache (null-terminated string bytes)
    try:
        with open(ptx_path, "wb") as f:
            f.write(ptx_bytes)
    except OSError:
        pass

    return ptx_bytes


def _ensure_module_loaded(device_idx: int) -> Dict[str, Tuple[ctypes.c_void_p, int, int, int, int]]:
    props = torch.cuda.get_device_properties(device_idx)
    if props.major < 8:
        raise RuntimeError(
            f"ACDM V3 cp.async kernels require Ampere (sm_80+) or Ada (sm_89); detected sm_{props.major}{props.minor}"
        )
    arch_key = f"compute_{props.major}{props.minor}"
    cache_key = f"{device_idx}_{arch_key}"
    if cache_key in _MODULE_CACHE:
        return _MODULE_CACHE[cache_key][1]

    nvcuda = _get_cuda_driver()
    ptx_bytes = _compile_or_load_ptx(arch_key)
    max_optin_smem = _get_max_optin_smem(device_idx)

    module = ctypes.c_void_p()
    ptx_buf = ctypes.create_string_buffer(ptx_bytes)
    res = nvcuda.cuModuleLoadData(ctypes.byref(module), ptx_buf)
    if res != 0:
        raise RuntimeError(f"cuModuleLoadData failed for {arch_key}: {res}")

    k_dict: Dict[str, Tuple[ctypes.c_void_p, int, int, int, int]] = {}
    for dtype_str in ("fp16", "bf16"):
        for bm, bn, threads, smem_bytes in TILE_CONFIGS:
            if smem_bytes > max_optin_smem:
                continue
            kname = f"acdm_v3_{dtype_str}_m{bm}_n{bn}"
            k_func = ctypes.c_void_p()
            res = nvcuda.cuModuleGetFunction(ctypes.byref(k_func), module, kname.encode("utf-8"))
            if res != 0:
                raise RuntimeError(f"cuModuleGetFunction for {kname} failed: {res}")
            if smem_bytes > 49152:
                # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_MEMORY_SIZE = 8
                res = nvcuda.cuFuncSetAttribute(k_func, 8, smem_bytes)
                if res != 0:
                    raise RuntimeError(f"cuFuncSetAttribute smem {smem_bytes} for {kname} failed: {res}")
            k_dict[kname] = (k_func, smem_bytes, threads, bm, bn)

    dq_dict: Dict[str, ctypes.c_void_p] = {}
    for dtype_str in ("fp16", "bf16"):
        dq_name = f"acdm_v3_dequant_add_{dtype_str}"
        dq_func = ctypes.c_void_p()
        res = nvcuda.cuModuleGetFunction(ctypes.byref(dq_func), module, dq_name.encode("utf-8"))
        if res != 0:
            raise RuntimeError(f"cuModuleGetFunction for {dq_name} failed: {res}")
        dq_dict[dtype_str] = dq_func

    gguf_dict: Dict[str, ctypes.c_void_p] = {}
    for qname in ("q8_0", "q4_0", "q5_0", "q3_k", "q4_k", "q5_k", "q6_k"):
        for dtype_str in ("fp16", "bf16"):
            fn_name = f"gguf_dequant_{qname}_{dtype_str}"
            fn_ptr = ctypes.c_void_p()
            res = nvcuda.cuModuleGetFunction(ctypes.byref(fn_ptr), module, fn_name.encode("utf-8"))
            if res != 0:
                raise RuntimeError(f"cuModuleGetFunction for {fn_name} failed: {res}")
            gguf_dict[f"{qname}_{dtype_str}"] = fn_ptr

    _DEQUANT_KERNELS[cache_key] = dq_dict
    _GGUF_KERNELS[cache_key] = gguf_dict
    _MODULE_CACHE[cache_key] = (module, k_dict)
    return k_dict


def compile_acdm_module(device_idx: int = 0) -> None:
    """Explicitly triggers auto-compilation / disk-cache load for the active GPU."""
    torch.zeros(1, device=f"cuda:{device_idx}")
    _ensure_module_loaded(device_idx)


def probe_hardware_capabilities(device_id: int = 0) -> dict:
    """Queries GPU architecture properties across RTX 30-series (Ampere) and 40-series (Ada)."""
    assert torch.cuda.is_available(), "CUDA device required for hardware probe."
    props = torch.cuda.get_device_properties(device_id)
    l2_raw = getattr(props, "L2_cache_size", getattr(props, "l2_cache_size", 0))
    l2_mb = l2_raw / (1024 * 1024)
    max_smem_optin = _get_max_optin_smem(device_id)
    return {
        "name": props.name,
        "major": props.major,
        "minor": props.minor,
        "arch": f"compute_{props.major}{props.minor}",
        "sm_count": props.multi_processor_count,
        "total_memory_gb": props.total_memory / (1024**3),
        "l2_cache_mb": l2_mb,
        "max_optin_smem_kb": max_smem_optin / 1024.0,
        "is_ampere_30_series": (props.major == 8 and props.minor in (0, 6)),
        "is_ada_40_series": (props.major == 8 and props.minor == 9),
    }


def _load_autotune_cache():
    global _AUTOTUNE_LOADED
    if _AUTOTUNE_LOADED:
        return
    _AUTOTUNE_LOADED = True
    if os.path.exists(_AUTOTUNE_PATH):
        try:
            with open(_AUTOTUNE_PATH, "r", encoding="utf-8") as f:
                raw = json.load(f)
            for k, v in raw.items():
                _AUTOTUNE_CACHE[k] = (int(v[0]), int(v[1]), int(v[2]))
        except Exception:
            pass


def _save_autotune_cache():
    try:
        os.makedirs(_CACHE_DIR, exist_ok=True)
        with open(_AUTOTUNE_PATH, "w", encoding="utf-8") as f:
            json.dump({k: list(v) for k, v in _AUTOTUNE_CACHE.items()}, f, indent=2)
    except OSError:
        pass


def _heuristic_tile_and_group(device_idx: int, M: int, N: int, K: int, k_dict: dict, dtype_str: str) -> Tuple[int, int, int]:
    """
    Hardware-aware analytical tile & GROUP_M selector for any RTX 30/40-series GPU.
    Balances wave occupancy across arbitrary SM counts and L2 cache capacity.
    """
    props = torch.cuda.get_device_properties(device_idx)
    sm_count = max(1, props.multi_processor_count)
    l2_mb = getattr(props, "L2_cache_size", 4 * 1024 * 1024) / (1024 * 1024)

    best_score = -1e9
    best_cfg = (64, 64, 8)
    for bm, bn, _, smem_bytes in TILE_CONFIGS:
        kname = f"acdm_v3_{dtype_str}_m{bm}_n{bn}"
        if kname not in k_dict:
            continue
        grid_m = (M + bm - 1) // bm
        grid_n = (N + bn - 1) // bn
        total_ctas = grid_m * grid_n
        # Estimate wave efficiency on this GPU's SM count (2 CTAs/SM possible when smem <= 48 KB)
        ctas_per_sm = 2 if smem_bytes <= 49152 else 1
        wave_capacity = sm_count * ctas_per_sm
        waves = (total_ctas + wave_capacity - 1) / wave_capacity
        wave_eff = total_ctas / (max(1, int(waves + 0.9999)) * wave_capacity)

        # Arithmetic intensity score (larger tiles reuse more data in registers/smem)
        compute_density = (bm * bn) / (bm + bn)
        # Penalize oversized tiles when M or N is small
        pad_waste = (grid_m * bm * grid_n * bn) / max(1, M * N)
        score = compute_density * wave_eff / pad_waste
        if score > best_score:
            best_score = score
            if _KERNEL_PROFILE == "video" and M >= 4096 and l2_mb >= 12.0:
                best_cfg = (bm, bn, 16)
            else:
                best_cfg = (bm, bn, 8 if l2_mb >= 12.0 else 4)

    return best_cfg


def _launch_kernel_raw(
    k_func: ctypes.c_void_p,
    smem_size: int,
    threads: int,
    bm: int,
    bn: int,
    group_m: int,
    x_2d: torch.Tensor,
    x_star: torch.Tensor,
    delta_int8: torch.Tensor,
    delta_scales: torch.Tensor,
    bias: Optional[torch.Tensor],
    out: torch.Tensor,
):
    M, K = x_2d.shape
    _, N = x_star.shape
    grid_m = (M + bm - 1) // bm
    grid_n = (N + bn - 1) // bn
    grid_dim_x = grid_m * grid_n

    has_bias = bias is not None
    kernel_args = [
        ctypes.c_uint64(x_2d.data_ptr()),
        ctypes.c_uint64(x_star.data_ptr()),
        ctypes.c_uint64(delta_int8.data_ptr()),
        ctypes.c_uint64(delta_scales.data_ptr()),
        ctypes.c_uint64(bias.data_ptr() if has_bias else 0),
        ctypes.c_uint64(out.data_ptr()),
        ctypes.c_int32(M),
        ctypes.c_int32(N),
        ctypes.c_int32(K),
        ctypes.c_int32(x_2d.stride(0)),
        ctypes.c_int32(x_2d.stride(1)),
        ctypes.c_int32(x_star.stride(0)),
        ctypes.c_int32(x_star.stride(1)),
        ctypes.c_int32(delta_int8.stride(0)),
        ctypes.c_int32(delta_int8.stride(1)),
        ctypes.c_int32(delta_scales.stride(0)),
        ctypes.c_int32(delta_scales.stride(1)),
        ctypes.c_int32(out.stride(0)),
        ctypes.c_int32(out.stride(1)),
        ctypes.c_int32(1 if has_bias else 0),
        ctypes.c_int32(group_m),
    ]
    args_ptrs = (ctypes.c_void_p * len(kernel_args))(
        *[ctypes.cast(ctypes.byref(arg), ctypes.c_void_p) for arg in kernel_args]
    )
    nvcuda = _get_cuda_driver()
    stream = ctypes.c_void_p(torch.cuda.current_stream(x_2d.device).cuda_stream)
    res = nvcuda.cuLaunchKernel(
        k_func,
        grid_dim_x, 1, 1,
        threads, 1, 1,
        smem_size, stream,
        args_ptrs, None,
    )
    if res != 0:
        raise RuntimeError(f"cuLaunchKernel failed with error code {res}")


def autotune_shape(
    x_2d: torch.Tensor,
    x_star: torch.Tensor,
    delta_int8: torch.Tensor,
    delta_scales: torch.Tensor,
    bias: Optional[torch.Tensor],
    out: torch.Tensor,
    warmup: int = 5,
    iters: int = 12,
) -> Tuple[int, int, int]:
    """Benchmarks all valid tile configs & GROUP_M for the current GPU and caches the winner."""
    device_idx = x_2d.device.index if x_2d.device.index is not None else 0
    props = torch.cuda.get_device_properties(device_idx)
    k_dict = _ensure_module_loaded(device_idx)
    dtype_str = "bf16" if x_2d.dtype == torch.bfloat16 else "fp16"
    M, K = x_2d.shape
    N = x_star.shape[1]

    best_ms = 1e9
    best_cfg = (64, 64, 8)
    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)

    for bm, bn, _, _ in TILE_CONFIGS:
        kname = f"acdm_v3_{dtype_str}_m{bm}_n{bn}"
        if kname not in k_dict:
            continue
        k_func, smem_size, threads, _, _ = k_dict[kname]
        for gm in (4, 8, 16):
            for _ in range(warmup):
                _launch_kernel_raw(k_func, smem_size, threads, bm, bn, gm, x_2d, x_star, delta_int8, delta_scales, bias, out)
            torch.cuda.synchronize(device_idx)
            samples = []
            for _ in range(iters):
                s_ev.record()
                _launch_kernel_raw(k_func, smem_size, threads, bm, bn, gm, x_2d, x_star, delta_int8, delta_scales, bias, out)
                e_ev.record()
                torch.cuda.synchronize(device_idx)
                samples.append(s_ev.elapsed_time(e_ev))
            ms = sorted(samples)[len(samples) // 2]
            if ms < best_ms:
                best_ms = ms
                best_cfg = (bm, bn, gm)

    cache_key = f"{props.name}_sm{props.major}{props.minor}_{M}_{N}_{K}_{dtype_str}"
    _AUTOTUNE_CACHE[cache_key] = best_cfg
    _save_autotune_cache()
    return best_cfg


def acdm_cuda_int8_gemm(
    x_2d: torch.Tensor,
    x_star: torch.Tensor,
    delta_int8: torch.Tensor,
    delta_scales: torch.Tensor,
    bias: Optional[torch.Tensor],
    out: torch.Tensor,
) -> None:
    """Low-level launcher for the auto-compiled V3 INT8 Dual-Stream CUDA kernel."""
    assert x_2d.is_cuda and x_star.is_cuda and delta_int8.is_cuda and delta_scales.is_cuda
    M, K = x_2d.shape
    K_w, N = x_star.shape
    assert K == K_w, f"Dim mismatch: activation K={K} vs weight K={K_w}"
    assert K % 32 == 0, f"K={K} must be divisible by 32"
    assert delta_int8.shape == (K, N), f"delta_int8 shape {delta_int8.shape} != ({K}, {N})"
    assert delta_scales.shape == (K // 32, N), f"delta_scales shape {delta_scales.shape} != ({K // 32}, {N})"
    if x_2d.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(f"acdm_cuda_int8_gemm only supports float16 and bfloat16, got {x_2d.dtype}")

    device_idx = x_2d.device.index if x_2d.device.index is not None else 0
    k_dict = _ensure_module_loaded(device_idx)
    dtype_str = "bf16" if x_2d.dtype == torch.bfloat16 else "fp16"

    _load_autotune_cache()
    props = torch.cuda.get_device_properties(device_idx)
    cache_key = f"{props.name}_sm{props.major}{props.minor}_{M}_{N}_{K}_{dtype_str}"

    force_tile = os.environ.get("ACDM_FORCE_TILE")
    if force_tile:
        parts = force_tile.lower().split("x")
        bm, bn = int(parts[0]), int(parts[1])
        gm = int(os.environ.get("ACDM_FORCE_GROUP_M", "8"))
    elif cache_key in _AUTOTUNE_CACHE:
        bm, bn, gm = _AUTOTUNE_CACHE[cache_key]
    elif os.environ.get("ACDM_AUTOTUNE", "0") == "1" and not torch.cuda.is_current_stream_capturing():
        bm, bn, gm = autotune_shape(x_2d, x_star, delta_int8, delta_scales, bias, out)
    else:
        bm, bn, gm = _heuristic_tile_and_group(device_idx, M, N, K, k_dict, dtype_str)

    kname = f"acdm_v3_{dtype_str}_m{bm}_n{bn}"
    k_func, smem_size, threads, bm, bn = k_dict[kname]
    _launch_kernel_raw(
        k_func, smem_size, threads, bm, bn, gm,
        x_2d, x_star, delta_int8, delta_scales, bias, out
    )


def _get_scratchpad(device: torch.device, dtype: torch.dtype, needed_elems: int) -> torch.Tensor:
    device_idx = device.index if device.index is not None else 0
    key = (device_idx, dtype)
    buf = _SCRATCHPAD_CACHE.get(key)
    # Default 16M elems (32 MB) covers up to 2048x8192 DiT projections with zero realloc
    min_elems = max(needed_elems, 16 * 1024 * 1024)
    if buf is None or buf.numel() < needed_elems:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Scratchpad buffer must be warmed up before CUDA Graph capture.")
        buf = torch.empty(min_elems, device=device, dtype=dtype)
        _SCRATCHPAD_CACHE[key] = buf
    return buf


def acdm_cuda_dequant_add_and_cublas(
    x_2d: torch.Tensor,
    x_star: torch.Tensor,
    delta_int8: torch.Tensor,
    delta_scales: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> torch.Tensor:
    """
    Single-pass NVRTC dequantize+anchor-add into a reusable 32 MB VRAM scratchpad [K, N],
    followed immediately by native cuBLAS GEMM (auto-tuned by NVIDIA across all 30/40-series GPUs).
    """
    M, K = x_2d.shape
    _, N = x_star.shape
    device_idx = x_2d.device.index if x_2d.device.index is not None else 0
    props = torch.cuda.get_device_properties(device_idx)
    arch_key = f"compute_{props.major}{props.minor}"
    cache_key = f"{device_idx}_{arch_key}"
    _ensure_module_loaded(device_idx)

    dtype_str = "bf16" if x_2d.dtype == torch.bfloat16 else "fp16"
    dq_func = _DEQUANT_KERNELS[cache_key][dtype_str]

    scratch = _get_scratchpad(x_2d.device, x_2d.dtype, K * N)
    w_kn = scratch[: K * N].view(K, N)

    threads = 256
    if (N % 8 == 0) and (x_star.data_ptr() & 15 == 0) and (delta_scales.data_ptr() & 15 == 0) and (delta_int8.data_ptr() & 7 == 0):
        total_work = K * (N // 8)
    else:
        total_work = K * N
    grid_x = (total_work + threads - 1) // threads

    kernel_args = [
        ctypes.c_uint64(x_star.data_ptr()),
        ctypes.c_uint64(delta_int8.data_ptr()),
        ctypes.c_uint64(delta_scales.data_ptr()),
        ctypes.c_uint64(w_kn.data_ptr()),
        ctypes.c_int32(K),
        ctypes.c_int32(N),
    ]
    args_ptrs = (ctypes.c_void_p * len(kernel_args))(
        *[ctypes.cast(ctypes.byref(arg), ctypes.c_void_p) for arg in kernel_args]
    )
    nvcuda = _get_cuda_driver()
    stream = ctypes.c_void_p(torch.cuda.current_stream(x_2d.device).cuda_stream)
    res = nvcuda.cuLaunchKernel(
        dq_func,
        grid_x, 1, 1,
        threads, 1, 1,
        0, stream,
        args_ptrs, None,
    )
    if res != 0:
        raise RuntimeError(f"cuLaunchKernel (dequant_add) failed with error code {res}")

    if bias is not None:
        return torch.addmm(bias, x_2d, w_kn)
    return torch.matmul(x_2d, w_kn)


@torch.library.custom_op("acdm::dual_stream_int8_linear", mutates_args=())
def dual_stream_int8_linear(
    x: torch.Tensor,
    x_star: torch.Tensor,
    delta_int8: torch.Tensor,
    delta_scales: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Executes single-pass dual-stream INT8 residual linear projection:
        Y = x * (x_star + dequant_int8(delta_int8, delta_scales)) + bias
    Automatically selects between zero-scratchpad fused WMMA (small M / forced tile)
    and NVRTC scratchpad-dequant + native cuBLAS (large M) for optimal 30/40-series speed.
    """
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
    M, K = x_2d.shape
    K_w, N = x_star.shape
    assert K == K_w, f"Dim mismatch: activation K={K} vs weight K={K_w}"

    if x.is_cuda:
        xs_c = x_star.contiguous()
        di_c = delta_int8.contiguous()
        ds_c = delta_scales.contiguous()
        bias_c = bias.contiguous() if bias is not None else None

        force_fused = (
            os.environ.get("ACDM_FORCE_FUSED", "0") == "1"
            or os.environ.get("ACDM_FORCE_TILE") is not None
            or os.environ.get("ACDM_AUTOTUNE", "0") == "1"
            or M < 64
        )
        if not force_fused:
            out = acdm_cuda_dequant_add_and_cublas(x_2d, xs_c, di_c, ds_c, bias_c)
        else:
            out = torch.empty((M, N), device=x.device, dtype=x.dtype)
            acdm_cuda_int8_gemm(x_2d, xs_c, di_c, ds_c, bias_c, out)
    else:
        w_hat = unpack_acdm_int8_reference(x_star, delta_int8, delta_scales)
        out = torch.matmul(x_2d.float(), w_hat.float())
        if bias is not None:
            out += bias.float()
        out = out.to(x.dtype)

    return out.reshape(*orig_shape[:-1], N)


@dual_stream_int8_linear.register_fake
def _(x, x_star, delta_int8, delta_scales, bias=None):
    assert x.ndim >= 1, f"Input x must have at least 1 dimension, got shape {x.shape}"
    assert x_star.ndim == 2, f"x_star must be 2D, got shape {x_star.shape}"
    K, N = x_star.shape
    assert x.shape[-1] == K, f"Dim mismatch: x features {x.shape[-1]} != x_star K {K}"
    assert delta_int8.shape == (K, N), f"delta_int8 shape mismatch: {delta_int8.shape} vs ({K}, {N})"
    assert delta_scales.shape == (K // 32, N), f"delta_scales shape mismatch: {delta_scales.shape} vs ({K // 32}, {N})"
    if bias is not None:
        assert bias.ndim == 1 and bias.shape[0] == N, f"bias shape {bias.shape} != ({N},)"
    return x.new_empty((*x.shape[:-1], N))


GGUF_QTYPE_ID_TO_NAME = {
    2: "q4_0",
    6: "q5_0",
    8: "q8_0",
    11: "q3_k",
    12: "q4_k",
    13: "q5_k",
    14: "q6_k",
}


def gguf_dequant_to_buffer(
    qdata: torch.Tensor,
    qtype_name: str,
    out_features: int,
    in_features: int,
    dtype: torch.dtype,
    out_buf: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Dequantizes raw packed GGML bytes on CUDA directly into a reusable [out_features, in_features]
    BF16/FP16 scratchpad using auto-compiled NVRTC kernels for sm_80/sm_86/sm_89.
    """
    qkey = qtype_name.lower()
    device_idx = qdata.device.index if qdata.device.index is not None else 0
    props = torch.cuda.get_device_properties(device_idx)
    cache_key = f"{device_idx}_compute_{props.major}{props.minor}"
    _ensure_module_loaded(device_idx)

    dtype_str = "bf16" if dtype == torch.bfloat16 else "fp16"
    fn_key = f"{qkey}_{dtype_str}"
    if fn_key not in _GGUF_KERNELS[cache_key]:
        raise ValueError(f"Unsupported GGUF quant type '{qtype_name}' for CUDA kernel.")
    fn_ptr = _GGUF_KERNELS[cache_key][fn_key]

    total = out_features * in_features
    max_scratch = 64 * 1024 * 1024 if _KERNEL_PROFILE == "video" else 128 * 1024 * 1024
    if out_buf is None:
        # Video profile caps persistent scratchpad at 64M elems (128 MB) to leave extra headroom for 3D attention
        if total <= max_scratch:
            scratch = _get_scratchpad(qdata.device, dtype, total)
            w_nk = scratch[:total].view(out_features, in_features)
        else:
            w_nk = torch.empty((out_features, in_features), device=qdata.device, dtype=dtype)
    else:
        w_nk = out_buf[:total].view(out_features, in_features)

    threads = 256
    grid_x = (total + threads - 1) // threads
    kernel_args = [
        ctypes.c_uint64(qdata.data_ptr()),
        ctypes.c_uint64(w_nk.data_ptr()),
        ctypes.c_int32(total),
    ]
    args_ptrs = (ctypes.c_void_p * len(kernel_args))(
        *[ctypes.cast(ctypes.byref(arg), ctypes.c_void_p) for arg in kernel_args]
    )
    nvcuda = _get_cuda_driver()
    stream = ctypes.c_void_p(torch.cuda.current_stream(qdata.device).cuda_stream)
    res = nvcuda.cuLaunchKernel(
        fn_ptr,
        grid_x, 1, 1,
        threads, 1, 1,
        0, stream,
        args_ptrs, None,
    )
    if res != 0:
        raise RuntimeError(f"cuLaunchKernel ({fn_key}) failed with error code {res}")
    return w_nk


@torch.library.custom_op("acdm::gguf_quant_linear", mutates_args=())
def gguf_quant_linear(
    x: torch.Tensor,
    qdata: torch.Tensor,
    qtype_name: str,
    out_features: int,
    in_features: int,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Single-pass NVRTC GGUF dequantize-to-scratchpad + native cuBLAS linear projection.
    Supports Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, and Q6_K on RTX 30/40-series GPUs.
    """
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
    assert x_2d.shape[-1] == in_features, f"Dim mismatch: x K={x_2d.shape[-1]} vs {in_features}"

    if x.is_cuda:
        w_nk = gguf_dequant_to_buffer(qdata.contiguous(), qtype_name, out_features, in_features, x.dtype)
        out = torch.nn.functional.linear(x_2d, w_nk, bias)
    else:
        import gguf
        qtype_enum = getattr(gguf.GGMLQuantizationType, qtype_name.upper())
        arr = gguf.quants.dequantize(qdata.cpu().numpy(), qtype_enum)
        w_nk = torch.from_numpy(arr).reshape(out_features, in_features).to(torch.float32)
        out = torch.matmul(x_2d.float(), w_nk.t())
        if bias is not None:
            out += bias.float()
        out = out.to(x.dtype)

    return out.reshape(*orig_shape[:-1], out_features)


@gguf_quant_linear.register_fake
def _(x, qdata, qtype_name, out_features, in_features, bias=None):
    assert x.ndim >= 1
    assert x.shape[-1] == in_features
    return x.new_empty((*x.shape[:-1], out_features))
