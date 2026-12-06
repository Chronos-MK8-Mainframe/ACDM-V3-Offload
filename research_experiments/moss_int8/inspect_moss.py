import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import torch
from safetensors import safe_open

model_path = "Test_model/moss_image_sft_int8_convrot.safetensors"
print(f"Inspecting metadata & keys from: {model_path} ...\n")

with safe_open(model_path, framework="pt", device="cpu") as f:
    keys = list(f.keys())
    print(f"Total tensors in file: {len(keys)}")
    
    # Check dtypes
    dtypes = {}
    shapes = {}
    for k in keys:
        slice_t = f.get_slice(k)
        dt = slice_t.get_dtype()
        dtypes[dt] = dtypes.get(dt, 0) + 1
        
    print(f"Dtype distribution: {dtypes}")
    
    print("\nSample keys (first 35):")
    for k in keys[:35]:
        slice_t = f.get_slice(k)
        print(f"  {k} -> shape: {slice_t.get_shape()}, dtype: {slice_t.get_dtype()}")

    # Prefixes & structural breakdown
    prefixes = set()
    for k in keys:
        parts = k.split('.')
        if len(parts) >= 2:
            prefixes.add('.'.join(parts[:2]))
    print(f"\nTop-level prefixes: {sorted(list(prefixes))}")
    
    # Check if there are int8 weights and scale tensors
    int8_keys = [k for k in keys if "int8" in k or f.get_slice(k).get_dtype() in ["I8", "U8"]]
    scale_keys = [k for k in keys if "scale" in k or "weight_scale" in k]
    print(f"Total integer (I8/U8) tensors: {len(int8_keys)}")
    print(f"Total scale tensors: {len(scale_keys)}")
    if scale_keys:
        print(f"Sample scale keys: {scale_keys[:10]}")
