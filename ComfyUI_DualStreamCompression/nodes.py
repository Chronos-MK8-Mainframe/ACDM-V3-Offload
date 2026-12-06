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
        OffloadModelBundle,
        decompose_safetensors_for_offload,
        unpack_acdm_int8_reference,
    )
    from acdm_offload import AsyncBlockPrefetcher
    from acdm_layers import ACDMLinear, attach_offload_hooks
except ImportError:
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from acdm_packer import (
        OffloadModelBundle,
        decompose_safetensors_for_offload,
        unpack_acdm_int8_reference,
    )
    from acdm_offload import AsyncBlockPrefetcher
    from acdm_layers import ACDMLinear, attach_offload_hooks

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


class DualStreamDiTLoader:
    """
    ComfyUI Custom Node: DualStreamDiTLoader (V3 Offloaded Inference)
    Loads standard DiT .safetensors models into the Async RAM-to-VRAM ACDM engine.
    """

    @classmethod
    def INPUT_TYPES(cls):
        files = []
        if COMFY_AVAILABLE:
            for cat in ("diffusion_models", "checkpoints"):
                try:
                    files.extend(folder_paths.get_filename_list(cat))
                except Exception:
                    pass
                try:
                    for folder in folder_paths.get_folder_paths(cat):
                        if os.path.exists(folder):
                            for fname in os.listdir(folder):
                                if fname.endswith(".safetensors"):
                                    files.append(fname)
                except Exception:
                    pass
        if not files:
            files = ["anima_turboV11.safetensors"]

        return {
            "required": {
                "model_name": (sorted(list(set(files))),),
                "mode": (["acdm_int8_offload", "lossless_bf16_offload", "acdm_int8_vram"], {"default": "acdm_int8_offload"}),
                "precision": (["bf16", "fp16"], {"default": "bf16"}),
            },
            "optional": {
                "prefetch_slots": ("INT", {"default": 2, "min": 2, "max": 4, "step": 1}),
                "keep_phase1_resident": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_offloaded_model"
    CATEGORY = "DualStreamCompression"

    def _resolve_model_path(self, model_name: str) -> str:
        if COMFY_AVAILABLE:
            for cat in ("diffusion_models", "checkpoints"):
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
    ):
        model_path = self._resolve_model_path(model_name)
        target_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(f"[DualStreamCompression V3] Decomposing {model_path} (mode={mode}, precision={precision})...")
        bundle = decompose_safetensors_for_offload(
            model_path=model_path,
            device=device,
            dtype=target_dtype,
            mode=mode,
            pin_memory=(device.type == "cuda"),
            keep_phase1_resident=keep_phase1_resident,
        )
        prefetcher = AsyncBlockPrefetcher(bundle, device=device, num_slots=prefetch_slots)
        mem = prefetcher.report_memory_mb()
        print(
            f"[DualStreamCompression V3] Anchors VRAM: {mem['anchors_vram_mb']:.1f} MB | "
            f"Resident VRAM: {bundle.stats['resident_vram_mb']:.1f} MB | "
            f"Staging Ring ({prefetch_slots} slots): {mem['staging_ring_vram_mb']:.1f} MB | "
            f"Pinned RAM: {mem['pinned_ram_mb']:.1f} MB"
        )

        if COMFY_AVAILABLE:
            import gc
            import types
            import comfy.model_management
            lazy_sd = LazyACDMStateDict(bundle)
            model_patcher = comfy.sd.load_diffusion_model_state_dict(
                lazy_sd,
                model_options={"dtype": target_dtype},
                disable_dynamic=True,
            )
            if model_patcher is None:
                raise RuntimeError(f"ComfyUI could not detect architecture for {model_path}")
            hooks = attach_offload_hooks(model_patcher.model, prefetcher)
            if not hooks:
                raise RuntimeError("Failed to attach ACDM offload hooks to any transformer blocks.")
            model_patcher.model.to(device)
            del bundle, lazy_sd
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
