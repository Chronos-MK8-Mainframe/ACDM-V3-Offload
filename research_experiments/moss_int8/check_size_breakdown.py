import sys
from safetensors import safe_open
from collections import defaultdict

model_path = "Test_model/moss_image_sft_int8_convrot.safetensors"

with safe_open(model_path, framework="pt", device="cpu") as f:
    size_by_type = defaultdict(int)
    count_by_type = defaultdict(int)
    for k in f.keys():
        s = f.get_slice(k)
        shape = s.get_shape()
        dtype = str(s.get_dtype())
        numel = 1
        for d in shape:
            numel *= d
        bytes_per_elem = 1 if '8' in dtype else (2 if '16' in dtype else 4)
        nbytes = numel * bytes_per_elem

        if k.endswith(".weight") and "proj." in k:
            size_by_type["int8_proj_weights"] += nbytes
            count_by_type["int8_proj_weights"] += 1
        elif k.endswith(".weight_scale"):
            size_by_type["weight_scales"] += nbytes
            count_by_type["weight_scales"] += 1
        elif k.endswith(".comfy_quant"):
            size_by_type["comfy_quant_metadata"] += nbytes
            count_by_type["comfy_quant_metadata"] += 1
        else:
            size_by_type["unquantized_bf16_fp32"] += nbytes
            count_by_type["unquantized_bf16_fp32"] += 1

    print("Size breakdown:")
    total = sum(size_by_type.values())
    for t, b in sorted(size_by_type.items(), key=lambda x: -x[1]):
        print(f"  {t:<25}: {b / (1024**2):>8.2f} MB ({b / (1024**3):.2f} GB, {b/total*100:>5.1f}%) [{count_by_type[t]} tensors]")
    print(f"  {'Total':<25}: {total / (1024**2):>8.2f} MB ({total / (1024**3):.2f} GB)")
