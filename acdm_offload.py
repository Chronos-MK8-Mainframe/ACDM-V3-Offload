"""
ACDM V3 Asynchronous RAM-to-VRAM Ring-Buffer Offload Engine.

Keeps VRAM minimal (shared BF16/FP16 phase anchors + 2-3 staging block slots + lightweight
non-block tensors) while streaming per-block INT8 residuals (or lossless BF16 weights) from
page-locked System RAM via a single contiguous cudaMemcpyAsync DMA per block overlapped
with Tensor Core computation on a dedicated CUDA stream.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import torch

from acdm_packer import OffloadModelBundle, OffloadedLayerSpec


def _align16(n: int) -> int:
    return (n + 15) & ~15


@dataclass
class _TensorSliceMeta:
    offset: int
    nbytes: int
    numel: int
    shape: Tuple[int, ...]
    dtype: torch.dtype


@dataclass
class _PackedHostBlock:
    block_id: int
    total_bytes: int
    host_buffer: torch.Tensor  # 1D uint8 CPU buffer (pinned if within OS budget, else pageable)
    is_pinned: bool
    layout: Dict[str, Dict[str, _TensorSliceMeta]]  # suffix -> field -> meta


class AsyncBlockPrefetcher:
    """
    Manages a fixed-size VRAM staging ring buffer and a dedicated CUDA copy stream.
    Each offloaded block's residuals + scales + biases are packed into one contiguous
    pinned-RAM buffer so each block transfers in a single DMA operation.
    """

    def __init__(
        self,
        bundle: OffloadModelBundle,
        device: str | torch.device = "cuda",
        num_slots: int = 2,
    ):
        assert num_slots >= 2, "Ring buffer requires at least 2 slots to overlap DMA with compute."
        self.device = torch.device(device)
        self.num_slots = num_slots
        self.mode = bundle.mode
        self.dtype = bundle.dtype
        self.anchors = bundle.anchors
        self.phase_map = bundle.phase_map
        self.block_prefix_map = bundle.block_prefix_map

        self.is_vram_resident = (bundle.mode == "acdm_int8_vram")
        self.block_order = sorted(bundle.block_layers.keys())
        self.block_index_map = {b_id: idx for idx, b_id in enumerate(self.block_order)}
        # Lightweight metadata without retaining duplicate host tensor references
        self.block_specs: Dict[int, Dict[str, Tuple[int, int, Optional[str], Optional[str]]]] = {
            b_id: {
                suffix: (spec.in_features, spec.out_features, spec.anchor_key, spec.qtype_name)
                for suffix, spec in specs.items()
            }
            for b_id, specs in bundle.block_layers.items()
        }

        self.host_blocks: Dict[int, _PackedHostBlock] = {}
        self.vram_resident_specs: Dict[int, Dict[str, OffloadedLayerSpec]] = {}
        self.max_block_bytes = 0

        if self.is_vram_resident:
            self.vram_resident_specs = bundle.block_layers
            self.staging_slots: List[torch.Tensor] = []
            self.copy_stream = None
            self.copy_ready_events = []
            self.compute_done_events = []
            self._slot_owner: Dict[int, Optional[int]] = {}
            self._prefetched_blocks = set()
            return

        # Determine safe OS pin_memory budget without exhausting Windows WDDM commit pool
        pin_budget_bytes = 3 * 1024**3
        try:
            import psutil
            vm = psutil.virtual_memory()
            bundle_host_bytes = 0
            for specs in bundle.block_layers.values():
                for spec in specs.values():
                    for ten in (spec.delta_int8_cpu, spec.delta_scales_cpu, spec.weight_kn_cpu, spec.qdata_cpu, spec.bias_cpu):
                        if ten is not None:
                            bundle_host_bytes += ten.numel() * ten.element_size()
            effective_avail = vm.available + bundle_host_bytes
            # Cap cudaHostAlloc at <= 25% of total RAM (~3.9 GB on 16 GB systems) to keep WDDM CUDA allocs safe
            pin_budget_bytes = max(512 * 1024**2, min(int(effective_avail * 0.45), int(vm.total * 0.25)))
        except Exception:
            pass

        pinned_used = 0
        has_unpinned = False

        # Pack each block into one contiguous buffer and immediately release source refs (1x RAM only)
        for b_id in self.block_order:
            specs = bundle.block_layers[b_id]
            offset = 0
            layout: Dict[str, Dict[str, _TensorSliceMeta]] = {}
            pending_copies: List[Tuple[int, int, torch.Tensor]] = []

            for suffix in sorted(specs.keys()):
                spec = specs[suffix]
                s_layout: Dict[str, _TensorSliceMeta] = {}
                fields = [
                    ("delta_int8", spec.delta_int8_cpu),
                    ("delta_scales", spec.delta_scales_cpu),
                    ("weight_kn", spec.weight_kn_cpu),
                    ("qdata", spec.qdata_cpu),
                    ("bias", spec.bias_cpu),
                ]
                for fname, t in fields:
                    if t is None:
                        continue
                    t_c = t.detach().cpu().contiguous()
                    nb = t_c.numel() * t_c.element_size()
                    s_layout[fname] = _TensorSliceMeta(
                        offset=offset,
                        nbytes=nb,
                        numel=t_c.numel(),
                        shape=tuple(t_c.shape),
                        dtype=t_c.dtype,
                    )
                    pending_copies.append((offset, nb, t_c))
                    offset += _align16(nb)
                layout[suffix] = s_layout
                # Release per-layer host refs so peak CPU RAM never doubles
                spec.delta_int8_cpu = None
                spec.delta_scales_cpu = None
                spec.weight_kn_cpu = None
                spec.qdata_cpu = None
                spec.bias_cpu = None

            total_bytes = _align16(offset)
            self.max_block_bytes = max(self.max_block_bytes, total_bytes)

            block_buf = torch.empty(max(16, total_bytes), dtype=torch.uint8)
            for off, nb, t_c in pending_copies:
                block_buf[off : off + nb].copy_(t_c.view(torch.uint8).reshape(-1))
            del pending_copies

            is_pinned = False
            if torch.cuda.is_available() and (pinned_used + total_bytes) <= pin_budget_bytes:
                try:
                    block_buf = block_buf.pin_memory()
                    is_pinned = True
                    pinned_used += total_bytes
                except Exception:
                    is_pinned = False
            if not is_pinned:
                has_unpinned = True

            self.host_blocks[b_id] = _PackedHostBlock(
                block_id=b_id,
                total_bytes=total_bytes,
                host_buffer=block_buf,
                is_pinned=is_pinned,
                layout=layout,
            )

        # Allocate pinned bounce slots only if any blocks fell back to pageable RAM
        self.bounce_slots: List[torch.Tensor] = []
        if has_unpinned and torch.cuda.is_available():
            try:
                self.bounce_slots = [
                    torch.empty(max(16, self.max_block_bytes), dtype=torch.uint8).pin_memory()
                    for _ in range(self.num_slots)
                ]
            except Exception:
                self.bounce_slots = []

        # Allocate reusable VRAM ring-buffer slots
        self.staging_slots = [
            torch.empty(max(16, self.max_block_bytes), dtype=torch.uint8, device=self.device)
            for _ in range(self.num_slots)
        ]

        self.copy_stream = torch.cuda.Stream(device=self.device)
        self.copy_ready_events = [torch.cuda.Event(enable_timing=False) for _ in range(self.num_slots)]
        self.compute_done_events = [torch.cuda.Event(enable_timing=False) for _ in range(self.num_slots)]
        # Signal initial compute_done on all slots so first prefetches do not block
        cur_stream = torch.cuda.current_stream(self.device)
        for ev in self.compute_done_events:
            ev.record(cur_stream)

        self._slot_owner = {s: None for s in range(self.num_slots)}
        self._prefetched_blocks = set()

    def slot_for_block(self, block_id: int) -> int:
        return self.block_index_map[block_id] % self.num_slots

    def prefetch_block(self, block_id: int) -> None:
        if self.is_vram_resident or block_id not in self.host_blocks:
            return
        slot = self.slot_for_block(block_id)
        if self._slot_owner.get(slot) == block_id and block_id in self._prefetched_blocks:
            return

        hb = self.host_blocks[block_id]
        slot_buf = self.staging_slots[slot][: hb.total_bytes]
        if hb.is_pinned or not self.bounce_slots:
            src_buf = hb.host_buffer[: hb.total_bytes]
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(self.compute_done_events[slot])
                slot_buf.copy_(src_buf, non_blocking=hb.is_pinned)
                self.copy_ready_events[slot].record(self.copy_stream)
        else:
            bounce = self.bounce_slots[slot][: hb.total_bytes]
            self.compute_done_events[slot].synchronize()
            bounce.copy_(hb.host_buffer[: hb.total_bytes])
            with torch.cuda.stream(self.copy_stream):
                slot_buf.copy_(bounce, non_blocking=True)
                self.copy_ready_events[slot].record(self.copy_stream)

        self._slot_owner[slot] = block_id
        self._prefetched_blocks.add(block_id)

    def prefetch_initial(self) -> None:
        """Queues the first (num_slots - 1) blocks ahead of execution."""
        if self.is_vram_resident or not self.block_order:
            return
        count = min(self.num_slots - 1, len(self.block_order))
        for i in range(count):
            self.prefetch_block(self.block_order[i])

    def acquire_block_tensors(
        self,
        block_id: int,
        prefetch_ahead: bool = True,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Ensures block_id's payload is ready in VRAM on the current compute stream,
        triggers async prefetch for the upcoming block, and returns zero-copy GPU views.
        """
        if self.is_vram_resident:
            out: Dict[str, Dict[str, torch.Tensor]] = {}
            for suffix, spec in self.vram_resident_specs[block_id].items():
                entry: Dict[str, torch.Tensor] = {}
                if spec.delta_int8_cpu is not None:
                    entry["delta_int8"] = spec.delta_int8_cpu
                if spec.delta_scales_cpu is not None:
                    entry["delta_scales"] = spec.delta_scales_cpu
                if spec.weight_kn_cpu is not None:
                    entry["weight_kn"] = spec.weight_kn_cpu
                if spec.qdata_cpu is not None:
                    entry["qdata"] = spec.qdata_cpu
                if spec.bias_cpu is not None:
                    entry["bias"] = spec.bias_cpu
                out[suffix] = entry
            return out

        slot = self.slot_for_block(block_id)
        if self._slot_owner.get(slot) != block_id or block_id not in self._prefetched_blocks:
            self.prefetch_block(block_id)

        compute_stream = torch.cuda.current_stream(self.device)
        compute_stream.wait_event(self.copy_ready_events[slot])

        # Trigger prefetch for next block in sequence (pipelined into a different ring slot)
        if prefetch_ahead:
            idx = self.block_index_map[block_id]
            next_idx = idx + (self.num_slots - 1)
            if next_idx < len(self.block_order):
                self.prefetch_block(self.block_order[next_idx])

        hb = self.host_blocks[block_id]
        slot_buf = self.staging_slots[slot]
        views: Dict[str, Dict[str, torch.Tensor]] = {}
        for suffix, s_layout in hb.layout.items():
            entry: Dict[str, torch.Tensor] = {}
            for fname, meta in s_layout.items():
                raw_slice = slot_buf[meta.offset : meta.offset + meta.nbytes]
                entry[fname] = raw_slice.view(meta.dtype).view(meta.shape)
            views[suffix] = entry
        return views

    def release_block(self, block_id: int) -> None:
        """Marks block_id's VRAM slot reusable once current compute_stream kernels finish."""
        if self.is_vram_resident or block_id not in self.host_blocks:
            return
        slot = self.slot_for_block(block_id)
        compute_stream = torch.cuda.current_stream(self.device)
        self.compute_done_events[slot].record(compute_stream)
        self._prefetched_blocks.discard(block_id)

    def reset_step(self) -> None:
        """Resets prefetch tracking at the start of a denoising step and queues initial blocks."""
        if self.is_vram_resident:
            return
        self._prefetched_blocks.clear()
        self.prefetch_initial()

    def release_vram(self) -> None:
        """Frees GPU staging slots, anchors, and dequant scratchpads when evicted by ComfyUI."""
        if self.is_vram_resident:
            return
        self.staging_slots = []
        for k in list(self.anchors.keys()):
            self.anchors[k] = self.anchors[k].cpu()
        self._slot_owner = {s: None for s in range(self.num_slots)}
        self._prefetched_blocks.clear()
        try:
            from acdm_kernels import release_scratchpad_cache
            release_scratchpad_cache()
        except Exception:
            pass

    def ensure_vram(self) -> None:
        """Restores GPU staging slots and anchors onto self.device before sampling."""
        if self.is_vram_resident:
            return
        for k in list(self.anchors.keys()):
            if not self.anchors[k].is_cuda:
                self.anchors[k] = self.anchors[k].to(device=self.device)
        if not self.staging_slots:
            self.staging_slots = [
                torch.empty(max(16, self.max_block_bytes), dtype=torch.uint8, device=self.device)
                for _ in range(self.num_slots)
            ]
            cur_stream = torch.cuda.current_stream(self.device)
            for ev in self.compute_done_events:
                ev.record(cur_stream)

    def report_memory_mb(self) -> Dict[str, float]:
        anchor_mb = sum(t.numel() * t.element_size() for t in self.anchors.values()) / (1024**2)
        staging_mb = sum(s.numel() * s.element_size() for s in self.staging_slots) / (1024**2)
        pinned_ram_mb = sum(hb.total_bytes for hb in self.host_blocks.values()) / (1024**2)
        return {
            "anchors_vram_mb": anchor_mb,
            "staging_ring_vram_mb": staging_mb,
            "pinned_ram_mb": pinned_ram_mb,
            "num_slots": float(self.num_slots),
            "max_block_mb": self.max_block_bytes / (1024**2),
        }
