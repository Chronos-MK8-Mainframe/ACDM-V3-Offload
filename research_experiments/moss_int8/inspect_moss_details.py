import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import torch
from safetensors import safe_open

model_path = "Test_model/moss_image_sft_int8_convrot.safetensors"

with safe_open(model_path, framework="pt", device="cpu") as f:
    # Read comfy_quant metadata
    cq_slice = f.get_tensor("layers.0.proj.q.comfy_quant")
    print(f"comfy_quant raw bytes ({len(cq_slice)} bytes):")
    try:
        text = bytes(cq_slice.tolist()).decode('utf-8', errors='ignore')
        print(f"  Decoded text: {text}")
    except Exception as e:
        print(f"  Raw: {cq_slice[:20]}")
        
    # Check total parameters
    total_elements = 0
    total_bytes = 0
    matrix_counts = {}
    
    for k in f.keys():
        s = f.get_slice(k)
        shape = s.get_shape()
        dt = s.get_dtype()
        numel = 1
        for d in shape:
            numel *= d
        total_elements += numel
        
        # Approximate size
        bpe = 1 if dt in ["I8", "U8"] else (2 if "16" in dt else 4)
        total_bytes += numel * bpe
        
        # Categorize
        if "proj." in k and k.endswith(".weight"):
            suffix = k.split("proj.")[1].replace(".weight", "")
            matrix_counts[suffix] = matrix_counts.get(suffix, 0) + 1

    print(f"\nTotal elements: {total_elements / 1e9:.2f} B")
    print(f"Total calculated uncompressed (FP16) size: {total_elements * 2 / (1024**3):.2f} GB")
    print(f"Current file size: {5413724040 / (1024**3):.2f} GB")
    print(f"Layer matrix projections across blocks: {matrix_counts}")
