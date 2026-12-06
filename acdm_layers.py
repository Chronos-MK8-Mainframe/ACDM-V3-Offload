"""
ACDM V3 Neural Network Layers, Projection Fusion & Offload Proxy Modules.

Provides:
- ACDMLinear / ACDMInt8Linear: Drop-in replacement for torch.nn.Linear using single-pass INT8 dual-stream GEMM.
- ACDMFusedQKVLinear: Fuses Q, K, V projections into a single [K, 3N] GEMM (3x less activation HBM reads).
- ACDMFusedGateUpLinear: Fuses Gate and Up projections into a single [K, 2N] GEMM (2x less activation HBM reads).
- ACDMOffloadedLinear: Lightweight proxy linear module reading staged INT8 deltas or lossless weights
  populated by AsyncBlockPrefetcher hooks, keeping per-block VRAM near zero.
- ACDMGraphRunner: CUDA Graph capture & replay wrapper.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from acdm_packer import pack_acdm_int8_weights, unpack_acdm_int8_reference
import acdm_kernels  # Ensures torch.ops.acdm.dual_stream_int8_linear is registered


class ACDMLinear(nn.Module):
    """
    Drop-in replacement for torch.nn.Linear executing single-pass fused INT8 ACDM GEMM.
    Stores shared phase anchor by reference and layer-specific Block-32 INT8 deltas.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        x_star: torch.Tensor,
        delta_int8: torch.Tensor,
        delta_scales: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.register_buffer("x_star", x_star.contiguous())
        self.register_buffer("delta_int8", delta_int8.contiguous())
        self.register_buffer("delta_scales", delta_scales.contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.contiguous())
        else:
            self.register_buffer("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ops.acdm.dual_stream_int8_linear(
            x, self.x_star, self.delta_int8, self.delta_scales, self.bias
        )

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        x_star_nk: torch.Tensor,
        group_size: int = 32,
    ) -> "ACDMLinear":
        """Constructs an ACDMLinear module from an existing torch.nn.Linear and shared anchor."""
        w = linear.weight.data  # [N, K]
        delta_nk = w - x_star_nk
        x_star_kn, delta_int8, scales = pack_acdm_int8_weights(x_star_nk, delta_nk, group_size=group_size)
        bias = linear.bias.data.clone() if linear.bias is not None else None
        return cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            x_star=x_star_kn,
            delta_int8=delta_int8,
            delta_scales=scales,
            bias=bias,
        )

    def to_linear(self) -> nn.Linear:
        """Reconstructs standard nn.Linear for mathematical reference and validation."""
        w_hat_kn = unpack_acdm_int8_reference(self.x_star, self.delta_int8, self.delta_scales)
        w_hat_nk = w_hat_kn.t().contiguous()
        linear = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.bias is not None,
            device=self.x_star.device,
            dtype=self.x_star.dtype,
        )
        linear.weight.data.copy_(w_hat_nk)
        if self.bias is not None:
            linear.bias.data.copy_(self.bias)
        return linear


ACDMInt8Linear = ACDMLinear


class ACDMGGUFLinear(nn.Module):
    """
    VRAM-resident quantized GGUF linear layer (keeps raw packed GGML bytes on GPU
    and dequantizes on-the-fly via NVRTC CUDA kernel + cuBLAS).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        qdata: torch.Tensor,
        qtype_name: str,
        bias: Optional[torch.Tensor] = None,
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.qtype_name = qtype_name
        self.compute_dtype = compute_dtype
        self.register_buffer("qdata", qdata.contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.contiguous())
        else:
            self.register_buffer("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != self.compute_dtype:
            x = x.to(self.compute_dtype)
        bias = self.bias.to(x.dtype) if (self.bias is not None and self.bias.dtype != x.dtype) else self.bias
        return torch.ops.acdm.gguf_quant_linear(
            x, self.qdata, self.qtype_name, self.out_features, self.in_features, bias
        )


class ACDMOffloadedLinear(nn.Module):
    """
    Zero-owned-residual proxy linear module for offloaded DiT blocks.
    Holds only a reference to the VRAM-resident shared phase anchor x_star (or None in lossless/gguf mode),
    while per-step delta_int8/delta_scales, weight_kn, or GGUF qdata views are bound dynamically by block hooks.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        x_star: Optional[torch.Tensor] = None,
        mode: str = "acdm_int8_offload",
        qtype_name: Optional[str] = None,
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.mode = mode
        self.qtype_name = qtype_name
        self.compute_dtype = compute_dtype
        if x_star is not None:
            self.register_buffer("x_star", x_star, persistent=False)
        else:
            self.register_buffer("x_star", None, persistent=False)

        self._active_payload: Optional[dict] = None

    def bind_payload(self, payload: Optional[dict]) -> None:
        self._active_payload = payload

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._active_payload is None:
            raise RuntimeError("ACDMOffloadedLinear invoked without active staged payload (missing pre-hook?).")
        p = self._active_payload
        bias = p.get("bias")
        if "qdata" in p:
            if x.dtype != self.compute_dtype:
                x = x.to(self.compute_dtype)
            if bias is not None and bias.dtype != x.dtype:
                bias = bias.to(x.dtype)
            return torch.ops.acdm.gguf_quant_linear(
                x, p["qdata"], self.qtype_name, self.out_features, self.in_features, bias
            )
        if "weight_kn" in p or self.mode == "lossless_bf16_offload":
            w_kn = p["weight_kn"]
            if x.dtype != w_kn.dtype:
                x = x.to(w_kn.dtype)
            return F.linear(x, w_kn.t(), bias)
        if x.dtype != self.x_star.dtype:
            x = x.to(self.x_star.dtype)
        return torch.ops.acdm.dual_stream_int8_linear(
            x, self.x_star, p["delta_int8"], p["delta_scales"], bias
        )


class ACDMFusedQKVLinear(nn.Module):
    """
    Offline projection fusion for Self-Attention (Q, K, V).
    Reads activation tensor once and executes a fused [K, 3N] GEMM,
    reducing activation HBM memory reads by 3x.
    """

    def __init__(
        self,
        in_features: int,
        out_features_per_head: int,
        x_star_fused: torch.Tensor,       # [K, 3 * N]
        delta_int8_fused: torch.Tensor,   # [K, 3 * N]
        delta_scales_fused: torch.Tensor, # [K // 32, 3 * N]
        bias_fused: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features_per_head = out_features_per_head
        self.total_out_features = out_features_per_head * 3

        self.register_buffer("x_star", x_star_fused.contiguous())
        self.register_buffer("delta_int8", delta_int8_fused.contiguous())
        self.register_buffer("delta_scales", delta_scales_fused.contiguous())
        if bias_fused is not None:
            self.register_buffer("bias", bias_fused.contiguous())
        else:
            self.register_buffer("bias", None)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fused_out = torch.ops.acdm.dual_stream_int8_linear(
            x, self.x_star, self.delta_int8, self.delta_scales, self.bias
        )
        q, k, v = fused_out.chunk(3, dim=-1)
        return q, k, v

    @classmethod
    def from_acdm_linears(
        cls,
        q_layer: ACDMLinear,
        k_layer: ACDMLinear,
        v_layer: ACDMLinear,
    ) -> "ACDMFusedQKVLinear":
        assert q_layer.in_features == k_layer.in_features == v_layer.in_features
        assert q_layer.out_features == k_layer.out_features == v_layer.out_features
        K = q_layer.in_features
        N = q_layer.out_features

        x_star_fused = torch.cat([q_layer.x_star, k_layer.x_star, v_layer.x_star], dim=1)
        delta_int8_fused = torch.cat([q_layer.delta_int8, k_layer.delta_int8, v_layer.delta_int8], dim=1)
        delta_scales_fused = torch.cat([q_layer.delta_scales, k_layer.delta_scales, v_layer.delta_scales], dim=1)

        has_bias = any(l.bias is not None for l in (q_layer, k_layer, v_layer))
        bias_fused = None
        if has_bias:
            b_q = q_layer.bias if q_layer.bias is not None else torch.zeros(N, device=q_layer.x_star.device, dtype=q_layer.x_star.dtype)
            b_k = k_layer.bias if k_layer.bias is not None else torch.zeros(N, device=k_layer.x_star.device, dtype=k_layer.x_star.dtype)
            b_v = v_layer.bias if v_layer.bias is not None else torch.zeros(N, device=v_layer.x_star.device, dtype=v_layer.x_star.dtype)
            bias_fused = torch.cat([b_q, b_k, b_v], dim=0)

        return cls(
            in_features=K,
            out_features_per_head=N,
            x_star_fused=x_star_fused,
            delta_int8_fused=delta_int8_fused,
            delta_scales_fused=delta_scales_fused,
            bias_fused=bias_fused,
        )

    @classmethod
    def from_qkv_linears(
        cls,
        q_proj: nn.Linear,
        k_proj: nn.Linear,
        v_proj: nn.Linear,
        x_star_q: torch.Tensor,
        x_star_k: torch.Tensor,
        x_star_v: torch.Tensor,
        group_size: int = 32,
    ) -> "ACDMFusedQKVLinear":
        assert q_proj.in_features == k_proj.in_features == v_proj.in_features
        assert q_proj.out_features == k_proj.out_features == v_proj.out_features
        K = q_proj.in_features
        N = q_proj.out_features

        w_fused = torch.cat([q_proj.weight.data, k_proj.weight.data, v_proj.weight.data], dim=0)
        x_star_fused_nk = torch.cat([x_star_q, x_star_k, x_star_v], dim=0)
        delta_fused_nk = w_fused - x_star_fused_nk
        x_star_kn, delta_int8, scales = pack_acdm_int8_weights(x_star_fused_nk, delta_fused_nk, group_size=group_size)

        has_bias = any(proj.bias is not None for proj in (q_proj, k_proj, v_proj))
        bias_fused = None
        if has_bias:
            b_q = q_proj.bias.data if q_proj.bias is not None else torch.zeros(N, device=w_fused.device, dtype=w_fused.dtype)
            b_k = k_proj.bias.data if k_proj.bias is not None else torch.zeros(N, device=w_fused.device, dtype=w_fused.dtype)
            b_v = v_proj.bias.data if v_proj.bias is not None else torch.zeros(N, device=w_fused.device, dtype=w_fused.dtype)
            bias_fused = torch.cat([b_q, b_k, b_v], dim=0)

        return cls(
            in_features=K,
            out_features_per_head=N,
            x_star_fused=x_star_kn,
            delta_int8_fused=delta_int8,
            delta_scales_fused=scales,
            bias_fused=bias_fused,
        )


class ACDMFusedGateUpLinear(nn.Module):
    """
    Offline projection fusion for SwiGLU / MLP (Gate + Up).
    Executes a single [K, 2N] GEMM, reducing activation HBM reads by 2x.
    """

    def __init__(
        self,
        in_features: int,
        out_features_per_proj: int,
        x_star_fused: torch.Tensor,       # [K, 2 * N]
        delta_int8_fused: torch.Tensor,   # [K, 2 * N]
        delta_scales_fused: torch.Tensor, # [K // 32, 2 * N]
        bias_fused: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features_per_proj = out_features_per_proj
        self.total_out_features = out_features_per_proj * 2

        self.register_buffer("x_star", x_star_fused.contiguous())
        self.register_buffer("delta_int8", delta_int8_fused.contiguous())
        self.register_buffer("delta_scales", delta_scales_fused.contiguous())
        if bias_fused is not None:
            self.register_buffer("bias", bias_fused.contiguous())
        else:
            self.register_buffer("bias", None)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        fused_out = torch.ops.acdm.dual_stream_int8_linear(
            x, self.x_star, self.delta_int8, self.delta_scales, self.bias
        )
        gate, up = fused_out.chunk(2, dim=-1)
        return gate, up

    @classmethod
    def from_acdm_linears(
        cls,
        gate_layer: ACDMLinear,
        up_layer: ACDMLinear,
    ) -> "ACDMFusedGateUpLinear":
        assert gate_layer.in_features == up_layer.in_features
        assert gate_layer.out_features == up_layer.out_features
        K = gate_layer.in_features
        N = gate_layer.out_features

        x_star_fused = torch.cat([gate_layer.x_star, up_layer.x_star], dim=1)
        delta_int8_fused = torch.cat([gate_layer.delta_int8, up_layer.delta_int8], dim=1)
        delta_scales_fused = torch.cat([gate_layer.delta_scales, up_layer.delta_scales], dim=1)

        has_bias = (gate_layer.bias is not None) or (up_layer.bias is not None)
        bias_fused = None
        if has_bias:
            b_gate = gate_layer.bias if gate_layer.bias is not None else torch.zeros(N, device=gate_layer.x_star.device, dtype=gate_layer.x_star.dtype)
            b_up = up_layer.bias if up_layer.bias is not None else torch.zeros(N, device=up_layer.x_star.device, dtype=up_layer.x_star.dtype)
            bias_fused = torch.cat([b_gate, b_up], dim=0)

        return cls(
            in_features=K,
            out_features_per_proj=N,
            x_star_fused=x_star_fused,
            delta_int8_fused=delta_int8_fused,
            delta_scales_fused=delta_scales_fused,
            bias_fused=bias_fused,
        )

    @classmethod
    def from_gate_up_linears(
        cls,
        gate_proj: nn.Linear,
        up_proj: nn.Linear,
        x_star_gate: torch.Tensor,
        x_star_up: torch.Tensor,
        group_size: int = 32,
    ) -> "ACDMFusedGateUpLinear":
        assert gate_proj.in_features == up_proj.in_features
        assert gate_proj.out_features == up_proj.out_features
        K = gate_proj.in_features
        N = gate_proj.out_features

        w_fused = torch.cat([gate_proj.weight.data, up_proj.weight.data], dim=0)
        x_star_fused_nk = torch.cat([x_star_gate, x_star_up], dim=0)
        delta_fused_nk = w_fused - x_star_fused_nk
        x_star_kn, delta_int8, scales = pack_acdm_int8_weights(x_star_fused_nk, delta_fused_nk, group_size=group_size)

        has_bias = (gate_proj.bias is not None) or (up_proj.bias is not None)
        bias_fused = None
        if has_bias:
            b_gate = gate_proj.bias.data if gate_proj.bias is not None else torch.zeros(N, device=w_fused.device, dtype=w_fused.dtype)
            b_up = up_proj.bias.data if up_proj.bias is not None else torch.zeros(N, device=w_fused.device, dtype=w_fused.dtype)
            bias_fused = torch.cat([b_gate, b_up], dim=0)

        return cls(
            in_features=K,
            out_features_per_proj=N,
            x_star_fused=x_star_kn,
            delta_int8_fused=delta_int8,
            delta_scales_fused=scales,
            bias_fused=bias_fused,
        )


def fuse_acdm_model_projections(model_or_dict):
    """
    Fuses separate Q, K, V projections and Gate, Up projections across an ACDM layer dictionary
    or nn.Module tree into unified single-pass fused layers.
    """
    if isinstance(model_or_dict, dict):
        fused_dict = dict(model_or_dict)
        q_keys = [k for k in model_or_dict.keys() if k.endswith(".q_proj") or k.endswith(".self_attn.q_proj")]
        for q_key in q_keys:
            base = q_key[:-7]
            k_key, v_key = base + ".k_proj", base + ".v_proj"
            if k_key in model_or_dict and v_key in model_or_dict:
                qm, km, vm = model_or_dict[q_key], model_or_dict[k_key], model_or_dict[v_key]
                if isinstance(qm, ACDMLinear) and isinstance(km, ACDMLinear) and isinstance(vm, ACDMLinear):
                    fused_dict[base + ".qkv_proj"] = ACDMFusedQKVLinear.from_acdm_linears(qm, km, vm)

        gate_keys = [k for k in model_or_dict.keys() if k.endswith(".gate_proj")]
        for g_key in gate_keys:
            base = g_key[:-10]
            u_key = base + ".up_proj"
            if u_key in model_or_dict:
                gm, um = model_or_dict[g_key], model_or_dict[u_key]
                if isinstance(gm, ACDMLinear) and isinstance(um, ACDMLinear):
                    fused_dict[base + ".gate_up_proj"] = ACDMFusedGateUpLinear.from_acdm_linears(gm, um)
        return fused_dict

    if isinstance(model_or_dict, nn.Module):
        for _, module in model_or_dict.named_modules():
            if hasattr(module, "q_proj") and hasattr(module, "k_proj") and hasattr(module, "v_proj"):
                q, k, v = module.q_proj, module.k_proj, module.v_proj
                if isinstance(q, ACDMLinear) and isinstance(k, ACDMLinear) and isinstance(v, ACDMLinear):
                    module.qkv_proj = ACDMFusedQKVLinear.from_acdm_linears(q, k, v)
            if hasattr(module, "gate_proj") and hasattr(module, "up_proj"):
                g, u = module.gate_proj, module.up_proj
                if isinstance(g, ACDMLinear) and isinstance(u, ACDMLinear):
                    module.gate_up_proj = ACDMFusedGateUpLinear.from_acdm_linears(g, u)
        return model_or_dict

    raise TypeError(f"Unsupported model type: {type(model_or_dict)}")


def _resolve_block_module(root_module: nn.Module, block_prefix: str) -> Optional[nn.Module]:
    """Resolves a block module even if ComfyUI stripped 'model.' or 'model.diffusion_model.' prefixes."""
    candidates = [block_prefix]
    for strip_p in ("model.diffusion_model.", "model.", "diffusion_model."):
        if block_prefix.startswith(strip_p):
            candidates.append(block_prefix[len(strip_p):])

    roots = [root_module]
    if hasattr(root_module, "diffusion_model"):
        roots.append(root_module.diffusion_model)

    for r in roots:
        for cand in candidates:
            cur = r
            ok = True
            for part in cand.split("."):
                if not hasattr(cur, part):
                    ok = False
                    break
                cur = getattr(cur, part)
            if ok and cur is not None:
                return cur
    return None


def attach_resident_gguf_layers(root_module: nn.Module, bundle) -> int:
    """Replaces non-block quantized linear layers with VRAM-resident ACDMGGUFLinear."""
    replaced = 0
    for prefix, (q_u8, qtype_name, K, N, bias_gpu) in bundle.resident_quant_layers.items():
        mod = _resolve_block_module(root_module, prefix)
        if mod is None:
            # Resolve parent & setattr
            parts = prefix.split(".")
            parent = _resolve_block_module(root_module, ".".join(parts[:-1])) if len(parts) > 1 else root_module
            if parent is None:
                continue
            attr = parts[-1]
        else:
            parts = prefix.split(".")
            parent = _resolve_block_module(root_module, ".".join(parts[:-1])) if len(parts) > 1 else root_module
            if parent is None:
                continue
            attr = parts[-1]
        layer = ACDMGGUFLinear(
            in_features=K,
            out_features=N,
            qdata=q_u8,
            qtype_name=qtype_name,
            bias=bias_gpu,
            compute_dtype=bundle.dtype,
        )
        setattr(parent, attr, layer)
        replaced += 1
    return replaced


def attach_offload_hooks(root_module: nn.Module, prefetcher) -> list:
    """
    Replaces linear projections in offloaded transformer blocks with ACDMOffloadedLinear
    and installs pre/post forward hooks driven by AsyncBlockPrefetcher.
    Returns list of hook handles so they can be cleanly removed if needed.
    """
    handles = []
    block_proxy_map = {}

    for b_id, block_prefix in prefetcher.block_prefix_map.items():
        if b_id not in prefetcher.block_specs:
            continue
        block_mod = _resolve_block_module(root_module, block_prefix)
        if block_mod is None:
            continue

        proxies = {}
        for suffix, spec_tuple in prefetcher.block_specs[b_id].items():
            if len(spec_tuple) == 4:
                in_f, out_f, anchor_key, qtype_name = spec_tuple
            else:
                in_f, out_f, anchor_key = spec_tuple
                qtype_name = None
            # suffix may be e.g. "self_attn.q_proj"
            sub_parts = suffix.split(".")
            parent = block_mod
            for sp in sub_parts[:-1]:
                parent = getattr(parent, sp, None)
                if parent is None:
                    break
            if parent is None:
                continue
            attr_name = sub_parts[-1]
            x_star = prefetcher.anchors.get(anchor_key) if anchor_key else None
            proxy = ACDMOffloadedLinear(
                in_features=in_f,
                out_features=out_f,
                x_star=x_star,
                mode=prefetcher.mode,
                qtype_name=qtype_name,
                compute_dtype=prefetcher.dtype,
            )
            setattr(parent, attr_name, proxy)
            proxies[suffix] = proxy

        block_proxy_map[b_id] = proxies

        def _make_pre_hook(bid):
            def _pre_hook(mod, args):
                if bid == prefetcher.block_order[0]:
                    prefetcher.reset_step()
                views = prefetcher.acquire_block_tensors(bid, prefetch_ahead=True)
                for sfx, prx in block_proxy_map[bid].items():
                    prx.bind_payload(views[sfx])
            return _pre_hook

        def _make_post_hook(bid):
            def _post_hook(mod, args, output):
                for prx in block_proxy_map[bid].values():
                    prx.bind_payload(None)
                prefetcher.release_block(bid)
            return _post_hook

        handles.append(block_mod.register_forward_pre_hook(_make_pre_hook(b_id)))
        handles.append(block_mod.register_forward_hook(_make_post_hook(b_id)))

    return handles


class ACDMGraphRunner:
    """
    CUDA Graph Execution Runner for VRAM-resident ACDM modules or callable pipelines.
    Eliminates Python dispatcher overhead.
    """

    def __init__(self, model_or_fn, *example_inputs, warmup_iters: int = 3):
        self.model_or_fn = model_or_fn
        self.graph = torch.cuda.CUDAGraph()
        self.static_inputs = [
            inp.clone().detach() if isinstance(inp, torch.Tensor) else inp
            for inp in example_inputs
        ]

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(warmup_iters):
                self.static_outputs = self.model_or_fn(*self.static_inputs)
        torch.cuda.current_stream().wait_stream(s)

        with torch.cuda.graph(self.graph):
            self.static_outputs = self.model_or_fn(*self.static_inputs)

    def __call__(self, *inputs):
        for static_inp, inp in zip(self.static_inputs, inputs):
            if isinstance(static_inp, torch.Tensor) and isinstance(inp, torch.Tensor):
                static_inp.copy_(inp)
        self.graph.replay()
        return self.static_outputs
