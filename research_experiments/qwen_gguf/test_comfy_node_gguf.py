import os
import sys

sys.path.insert(0, os.path.abspath("."))
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import torch
from ComfyUI_DualStreamCompression.nodes import DualStreamDiTLoader

model_file = "Test_model/qwen-image-2.1-UC-ACDM-Q4_0.gguf"
print("==================================================================", flush=True)
print("TESTING ComfyUI_DualStreamCompression NODE PACK FOR GGUF LOADING", flush=True)
print(f"Target model: {model_file}", flush=True)
print("==================================================================\n", flush=True)

# 1. Test INPUT_TYPES
input_types = DualStreamDiTLoader.INPUT_TYPES()
print("1. Checking Node INPUT_TYPES ...", flush=True)
dropdown_files = input_types["required"]["model_name"][0]
print(f"   Dropdown files ({len(dropdown_files)}): {dropdown_files[:5]}", flush=True)
assert any(f.endswith(".gguf") for f in dropdown_files), "GGUF model not in dropdown list!"
print("   [Pass] GGUF files recognized in INPUT_TYPES dropdown.\n", flush=True)

# 2. Test Execution & Weight Reconstruction
loader = DualStreamDiTLoader()

print("2. Loading model via DualStreamDiTLoader (precision='bf16') ...", flush=True)
out = loader.load_compressed_model(model_file, precision="bf16")
state_dict = out[0]

print(f"\n3. Verification of Returned State Dict:", flush=True)
print(f"   Returned object type: {type(state_dict)}", flush=True)
print(f"   Total reconstructed tensors: {len(state_dict)} (Expected: 297)", flush=True)
assert len(state_dict) == 297, f"Expected 297 tensors, got {len(state_dict)}"

# 4. Check for specific critical tensors
critical_keys = [
    "img_in.weight",
    "txt_in.in_layer.weight",
    "modulation.1.weight",
    "transformer_blocks.0.attn.to_q.weight",      # Phase 1 pristine
    "transformer_blocks.4.attn.to_q.weight",      # Phase 2 ACDM reconstructed
    "transformer_blocks.10.img_mlp.proj.weight",  # Phase 2 ACDM reconstructed
    "transformer_blocks.26.attn.to_q.weight",     # Phase 3 ACDM reconstructed
    "transformer_blocks.31.img_mlp.out.weight",   # Phase 3 ACDM reconstructed
]

print("\n4. Verifying critical tensor shapes, types, and numerical validity:", flush=True)
for k in critical_keys:
    assert k in state_dict, f"Missing key: {k}"
    t = state_dict[k]
    assert isinstance(t, torch.Tensor), f"Not a torch.Tensor: {k} ({type(t)})"
    assert t.dtype == torch.bfloat16, f"Expected bfloat16, got {t.dtype} for {k}"
    assert not torch.isnan(t).any(), f"NaN detected in {k}"
    assert not torch.isinf(t).any(), f"Inf detected in {k}"
    print(f"   {k:<45} | Shape: {str(list(t.shape)):<16} | Dtype: {str(t.dtype):<15} | Min: {t.min().item():+.4f}, Max: {t.max().item():+.4f}", flush=True)

print("\n==================================================================", flush=True)
print("ALL TESTS PASSED: ComfyUI_DualStreamCompression correctly and robustly loads GGUF models!", flush=True)
print("==================================================================", flush=True)
