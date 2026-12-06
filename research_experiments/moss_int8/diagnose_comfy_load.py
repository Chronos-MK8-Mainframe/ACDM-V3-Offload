import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import torch
from safetensors import safe_open

comp_path = "Test_model/moss_image_sft_acdm_int4.safetensors"
orig_path = "Test_model/moss_image_sft_int8_convrot.safetensors"

print("Diagnosing ComfyUI state_dict structure...\n")

with safe_open(orig_path, framework="pt", device="cpu") as f_orig:
    orig_keys = set(f_orig.keys())
    cq_sample = f_orig.get_tensor("layers.0.proj.q.comfy_quant")
    print("Sample comfy_quant bytes from original model:")
    print(" ", bytes(cq_sample.tolist()).decode('utf-8'))

with safe_open(comp_path, framework="pt", device="cpu") as f_comp:
    comp_keys = set(f_comp.keys())

print(f"\nOriginal file key count:   {len(orig_keys)}")
print(f"Compressed file key count: {len(comp_keys)}")

# Check what happened to comfy_quant in the compressed model
cq_in_comp = [k for k in comp_keys if "comfy_quant" in k]
print(f"comfy_quant keys preserved in compressed file: {len(cq_in_comp)}")

# Notice: In the compressed file, only 30 comfy_quant keys were kept (for layers 0-4)!
# Layers 5 to 41 lost their comfy_quant keys!
missing_cqs = [k for k in orig_keys if "comfy_quant" in k and k not in comp_keys]
print(f"comfy_quant keys missing for compressed layers: {len(missing_cqs)}")
print("First 5 missing comfy_quant keys:", missing_cqs[:5])
