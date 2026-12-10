"""
ComfyUI Custom Node: DualStreamCompression (V3 High-Accuracy Offloaded Inference)

Loads standard uncompressed DiT checkpoints (.safetensors), automatically detects
functional depth phases, pins shared BF16/FP16 anchors (X*) in VRAM, and streams
Block-32 INT8 residuals (or lossless BF16 weights) from page-locked System RAM via
asynchronous double-buffered DMA overlapped with auto-compiled 30/40-series CUDA kernels.
"""

import os
import sys
import torch
from safetensors import safe_open

try:
    from acdm_packer import (
        BLOCK_KEY_PATTERN,
        OffloadModelBundle,
        decompose_safetensors_for_offload,
        decompose_gguf_for_offload,
        unpack_acdm_int8_reference,
    )
    from acdm_kernels import set_kernel_profile
    from acdm_offload import AsyncBlockPrefetcher
    from acdm_layers import ACDMLinear, attach_offload_hooks, attach_resident_gguf_layers
except ImportError:
    _here = os.path.dirname(os.path.realpath(__file__))
    for _cand in (_here, os.path.abspath(os.path.join(_here, ".."))):
        if _cand not in sys.path:
            sys.path.insert(0, _cand)
    from acdm_packer import (
        BLOCK_KEY_PATTERN,
        OffloadModelBundle,
        decompose_safetensors_for_offload,
        decompose_gguf_for_offload,
        unpack_acdm_int8_reference,
    )
    from acdm_kernels import set_kernel_profile
    from acdm_offload import AsyncBlockPrefetcher
    from acdm_layers import ACDMLinear, attach_offload_hooks, attach_resident_gguf_layers

try:
    import folder_paths
    import comfy.sd
    COMFY_AVAILABLE = True
except ImportError:
    COMFY_AVAILABLE = False


class LazyACDMStateDict(dict):
    """
    On-demand virtual state_dict over an OffloadModelBundle.
    Reconstructs full [N, K] weights lazily only when accessed by ComfyUI initialization
    so host RAM never spikes during model instantiation.
    """

    def __init__(self, bundle: OffloadModelBundle):
        super().__init__()
        self.bundle = bundle
        self._keys = list(bundle.resident_tensors.keys())
        self._offload_lookup = {}

        for b_id, specs in bundle.block_layers.items():
            for suffix, spec in specs.items():
                w_key = f"{spec.layer_name}.weight"
                self._keys.append(w_key)
                self._offload_lookup[w_key] = ("weight", b_id, suffix, spec)
                if spec.bias_cpu is not None:
                    b_key = f"{spec.layer_name}.bias"
                    self._keys.append(b_key)
                    self._offload_lookup[b_key] = ("bias", b_id, suffix, spec)

        self._key_set = set(self._keys)

    def __len__(self):
        return len(self._keys)

    def __iter__(self):
        return iter(self._keys)

    def keys(self):
        return self._keys

    def __contains__(self, key):
        return key in self._key_set

    def __getitem__(self, key):
        if key in self.bundle.resident_tensors:
            return self.bundle.resident_tensors[key]
        if key not in self._offload_lookup:
            raise KeyError(key)

        kind, _, _, spec = self._offload_lookup[key]
        if kind == "bias":
            return spec.bias_cpu
        if spec.weight_kn_cpu is not None:
            return spec.weight_kn_cpu.t().contiguous()
        x_star = self.bundle.anchors[spec.anchor_key].cpu()
        w_kn = unpack_acdm_int8_reference(x_star, spec.delta_int8_cpu.cpu(), spec.delta_scales_cpu.cpu())
        return w_kn.t().contiguous()

    def values(self):
        for k in self._keys:
            yield self[k]

    def items(self):
        for k in self._keys:
            yield k, self[k]

    def get(self, key, default=None):
        return self[key] if key in self else default

    def pop(self, key, default=None):
        if key not in self._key_set:
            return default
        val = self[key]
        self._key_set.remove(key)
        self._keys.remove(key)
        return val


def _materialize_non_persistent_meta_buffers(root_module: torch.nn.Module, device: torch.device) -> None:
    """Re-initialize non-persistent positional buffers that ComfyUI leaves on meta."""
    for mod in root_module.modules():
        for buf_name, buf in list(mod.named_buffers(recurse=False)):
            if buf.device.type != "meta":
                continue
            if buf_name in ("dim_spatial_range", "dim_temporal_range"):
                dim = buf.numel() * 2
                val = torch.arange(0, dim, 2, device=device, dtype=buf.dtype)[: buf.numel()] / float(dim)
                mod.register_buffer(buf_name, val, persistent=False)


def _detect_video_model(model_path: str) -> bool:
    """Detects high-block-count Video DiTs (HunyuanVideo 60 blocks, Wan 40 blocks, etc.) from header metadata."""
    try:
        if model_path.lower().endswith(".gguf"):
            import gguf
            names = [t.name for t in gguf.GGUFReader(model_path).tensors]
        else:
            with safe_open(model_path, framework="pt", device="cpu") as f:
                names = list(f.keys())
        block_ids = set()
        for k in names:
            m = BLOCK_KEY_PATTERN.match(k)
            if m:
                block_ids.add((m.group(1), int(m.group(2))))
        has_dual_stream = any("double_blocks" in r for r, _ in block_ids) and any(
            "single_blocks" in r for r, _ in block_ids
        )
        return has_dual_stream or len(block_ids) >= 36
    except Exception:
        return False


class DualStreamDiTLoader:
    """
    ComfyUI Custom Node: DualStreamDiTLoader (V3 Offloaded Inference)
    Loads standard DiT .safetensors models into the Async RAM-to-VRAM ACDM engine.
    """

    @classmethod
    def INPUT_TYPES(cls):
        files = []
        if COMFY_AVAILABLE:
            for cat in ("diffusion_models", "unet", "checkpoints"):
                try:
                    files.extend(folder_paths.get_filename_list(cat))
                except Exception:
                    pass
                try:
                    for folder in folder_paths.get_folder_paths(cat):
                        if os.path.exists(folder):
                            for fname in os.listdir(folder):
                                if fname.endswith(".safetensors") or fname.endswith(".gguf"):
                                    files.append(fname)
                except Exception:
                    pass
        if not files:
            files = ["anima_turboV11.safetensors", "krea2_turbo-Q5_K_M.gguf"]

        return {
            "required": {
                "model_name": (sorted(list(set(files))),),
                "mode": (["acdm_int8_offload", "lossless_bf16_offload", "acdm_int8_vram"], {"default": "acdm_int8_offload"}),
                "precision": (["bf16", "fp16"], {"default": "bf16"}),
            },
            "optional": {
                "prefetch_slots": ("INT", {"default": 2, "min": 2, "max": 4, "step": 1}),
                "keep_phase1_resident": ("BOOLEAN", {"default": True}),
                "profile": (["auto", "video_balanced", "video_min_vram", "image"], {"default": "auto"}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_offloaded_model"
    CATEGORY = "DualStreamCompression"

    def _resolve_model_path(self, model_name: str) -> str:
        if COMFY_AVAILABLE:
            for cat in ("diffusion_models", "unet", "checkpoints"):
                p = folder_paths.get_full_path(cat, model_name)
                if p is not None and os.path.exists(p):
                    return p
                try:
                    for folder in folder_paths.get_folder_paths(cat):
                        cand = os.path.join(folder, model_name)
                        if os.path.exists(cand):
                            return cand
                except Exception:
                    pass
        if os.path.exists(model_name):
            return model_name
        raise FileNotFoundError(f"Model file not found: {model_name}")

    def load_offloaded_model(
        self,
        model_name: str,
        mode: str = "acdm_int8_offload",
        precision: str = "bf16",
        prefetch_slots: int = 2,
        keep_phase1_resident: bool = True,
        profile: str = "auto",
    ):
        model_path = self._resolve_model_path(model_name)
        target_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        is_gguf = model_path.lower().endswith(".gguf")

        if profile == "auto":
            eff_profile = "video_min_vram" if _detect_video_model(model_path) else "image"
        else:
            eff_profile = profile

        is_video = eff_profile.startswith("video")
        set_kernel_profile("video" if is_video else "image")

        eff_slots = prefetch_slots
        if eff_profile == "video_balanced" and prefetch_slots == 2:
            eff_slots = 3

        static_pin_mb = 0.0
        if eff_profile == "video_balanced" and device.type == "cuda":
            vram_mb = torch.cuda.get_device_properties(device.index or 0).total_memory / (1024**2)
            # Keep >= 4.5 GB headroom for 3D attention + tiled VAE + staging ring
            static_pin_mb = float(min(1200.0, max(0.0, vram_mb - 4500.0)))

        if is_gguf:
            print(
                f"[DualStreamCompression V3] Loading GGUF {model_path} "
                f"(precision={precision}, profile={eff_profile}, slots={eff_slots}, static_pin={static_pin_mb:.0f} MB)..."
            )
            bundle = decompose_gguf_for_offload(
                model_path=model_path,
                device=device,
                dtype=target_dtype,
                keep_phase1_resident=(False if os.path.getsize(model_path) > 5 * 1024**3 else keep_phase1_resident),
                static_pin_budget_mb=static_pin_mb,
            )
        else:
            print(f"[DualStreamCompression V3] Decomposing {model_path} (mode={mode}, precision={precision}, profile={eff_profile})...")
            bundle = decompose_safetensors_for_offload(
                model_path=model_path,
                device=device,
                dtype=target_dtype,
                mode=mode,
                pin_memory=(device.type == "cuda"),
                keep_phase1_resident=keep_phase1_resident,
            )

        prefetcher = AsyncBlockPrefetcher(bundle, device=device, num_slots=eff_slots)
        mem = prefetcher.report_memory_mb()
        print(
            f"[DualStreamCompression V3] Anchors VRAM: {mem['anchors_vram_mb']:.1f} MB | "
            f"Resident VRAM: {bundle.stats['resident_vram_mb']:.1f} MB | "
            f"Staging Ring ({eff_slots} slots): {mem['staging_ring_vram_mb']:.1f} MB | "
            f"Pinned RAM: {mem['pinned_ram_mb']:.1f} MB"
        )

        if COMFY_AVAILABLE:
            import gc
            import types
            import comfy.model_detection
            import comfy.model_management
            import comfy.model_patcher
            import comfy.utils

            # Unified zero-RAM meta skeleton instantiation for both .safetensors and .gguf
            meta_sd = {}
            for k, t in bundle.resident_tensors.items():
                meta_sd[k] = torch.empty(t.shape, device="meta", dtype=target_dtype)
            for pfx, (_, _, K, N, bias_g) in bundle.resident_quant_layers.items():
                meta_sd[f"{pfx}.weight"] = torch.empty((N, K), device="meta", dtype=target_dtype)
                if bias_g is not None:
                    meta_sd[f"{pfx}.bias"] = torch.empty(bias_g.shape, device="meta", dtype=target_dtype)
            for specs in bundle.block_layers.values():
                for spec in specs.values():
                    meta_sd[f"{spec.layer_name}.weight"] = torch.empty(
                        (spec.out_features, spec.in_features), device="meta", dtype=target_dtype
                    )
                    if spec.bias_cpu is not None:
                        meta_sd[f"{spec.layer_name}.bias"] = torch.empty(
                            (spec.out_features,), device="meta", dtype=target_dtype
                        )

            diff_prefix = comfy.model_detection.unet_prefix_from_state_dict(meta_sd)
            if diff_prefix:
                temp_sd = comfy.utils.state_dict_prefix_replace(meta_sd, {diff_prefix: ""}, filter_keys=True)
                if len(temp_sd) > 0:
                    meta_sd = temp_sd
                else:
                    diff_prefix = ""
            model_config = comfy.model_detection.model_config_from_unet(meta_sd, "")
            if model_config is None:
                raise RuntimeError(f"ComfyUI could not detect architecture for {model_path}")
            model_config.set_inference_dtype(target_dtype, None, device=device)
            model = model_config.get_model(meta_sd, "", device="meta")

            # Assign resident tensors onto device using ComfyUI's state_dict key remapping
            _dummy_meta = torch.empty((1,), device="meta")

            def _map_comfy_weight_key(orig_w_key: str) -> str:
                rk = orig_w_key[len(diff_prefix):] if (diff_prefix and orig_w_key.startswith(diff_prefix)) else orig_w_key
                mapped = model_config.process_unet_state_dict({rk: _dummy_meta})
                return next(iter(mapped.keys())) if mapped else rk

            res_sd = {}
            for k, t in bundle.resident_tensors.items():
                rk = k[len(diff_prefix):] if (diff_prefix and k.startswith(diff_prefix)) else k
                res_sd[rk] = t
            res_sd = model_config.process_unet_state_dict(res_sd)
            model.diffusion_model.load_state_dict(res_sd, strict=False, assign=True)
            _materialize_non_persistent_meta_buffers(model.diffusion_model, device)

            if bundle.resident_quant_layers:
                remapped_rql = {}
                for pfx, val in bundle.resident_quant_layers.items():
                    mapped_pfx = _map_comfy_weight_key(f"{pfx}.weight")[:-7]
                    remapped_rql[mapped_pfx] = val
                bundle.resident_quant_layers = remapped_rql
                attach_resident_gguf_layers(model.diffusion_model, bundle)

            for bid, b_pfx in list(prefetcher.block_prefix_map.items()):
                stripped_bpfx = b_pfx[len(diff_prefix):] if (diff_prefix and b_pfx.startswith(diff_prefix)) else b_pfx
                prefetcher.block_prefix_map[bid] = stripped_bpfx
                specs_d = prefetcher.block_specs[bid]
                for sfx in list(specs_d.keys()):
                    mapped_pfx = _map_comfy_weight_key(f"{b_pfx}.{sfx}.weight")[:-7]
                    new_sfx = mapped_pfx[len(stripped_bpfx) + 1 :] if mapped_pfx.startswith(stripped_bpfx + ".") else sfx
                    if new_sfx != sfx:
                        specs_d[new_sfx] = specs_d.pop(sfx)
                        if bid in prefetcher.host_blocks and sfx in prefetcher.host_blocks[bid].layout:
                            hb_lay = prefetcher.host_blocks[bid].layout
                            hb_lay[new_sfx] = hb_lay.pop(sfx)
                        if bid in prefetcher.vram_resident_specs and sfx in prefetcher.vram_resident_specs[bid]:
                            vr_d = prefetcher.vram_resident_specs[bid]
                            vr_d[new_sfx] = vr_d.pop(sfx)

            hooks = attach_offload_hooks(model.diffusion_model, prefetcher)
            model_patcher = comfy.model_patcher.ModelPatcher(
                model, load_device=device, offload_device=torch.device("cpu")
            )

            if not hooks:
                raise RuntimeError("Failed to attach ACDM offload hooks to any transformer blocks.")
            del bundle
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # Report accurate reduced VRAM footprint to ComfyUI's memory manager
            res_bytes = comfy.model_management.module_size(model_patcher.model)
            anchor_bytes = sum(t.numel() * t.element_size() for t in prefetcher.anchors.values())
            staging_bytes = sum(s.numel() * s.element_size() for s in prefetcher.staging_slots)
            model_patcher.size = res_bytes + anchor_bytes + staging_bytes

            # Hook ComfyUI's patch/unpatch lifecycle so VAE/Upscale can evict ACDM VRAM cleanly
            orig_unpatch = model_patcher.unpatch_model
            orig_patch = model_patcher.patch_model

            def _acdm_unpatch(self_mp, device_to=None, unpatch_weights=True):
                orig_unpatch(device_to=device_to, unpatch_weights=unpatch_weights)
                if device_to is not None and comfy.model_management.is_device_cpu(device_to):
                    prefetcher.release_vram()

            def _acdm_patch(self_mp, device_to=None, lowvram_model_memory=0, load_weights=True, force_patch_weights=False):
                prefetcher.ensure_vram()
                # Re-sync proxy anchor pointers after ensure_vram
                for m in self_mp.model.modules():
                    if hasattr(m, "x_star") and m.x_star is not None and not m.x_star.is_cuda and device_to is not None:
                        m.x_star = m.x_star.to(device=device_to)
                return orig_patch(
                    device_to=device_to,
                    lowvram_model_memory=lowvram_model_memory,
                    load_weights=load_weights,
                    force_patch_weights=force_patch_weights,
                )

            model_patcher.unpatch_model = types.MethodType(_acdm_unpatch, model_patcher)
            model_patcher.patch_model = types.MethodType(_acdm_patch, model_patcher)
            model_patcher._acdm_prefetcher = prefetcher
            model_patcher._acdm_hooks = hooks
            return (model_patcher,)

        return ((bundle, prefetcher),)


DualStreamOffloadDiTLoader = DualStreamDiTLoader


def load_acdm_offload_bundle(
    model_path: str,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    mode: str = "acdm_int8_offload",
    num_slots: int = 2,
    keep_phase1_resident: bool = True,
) -> tuple[OffloadModelBundle, AsyncBlockPrefetcher]:
    """Convenience helper for standalone PyTorch scripts."""
    bundle = decompose_safetensors_for_offload(
        model_path=model_path,
        device=device,
        dtype=dtype,
        mode=mode,
        pin_memory=(torch.device(device).type == "cuda"),
        keep_phase1_resident=keep_phase1_resident,
    )
    prefetcher = AsyncBlockPrefetcher(bundle, device=device, num_slots=num_slots)
    return bundle, prefetcher


NODE_CLASS_MAPPINGS = {
    "DualStreamDiTLoader": DualStreamDiTLoader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DualStreamDiTLoader": "Load High-Accuracy DiT (ACDM Offload) 🚀",
}
