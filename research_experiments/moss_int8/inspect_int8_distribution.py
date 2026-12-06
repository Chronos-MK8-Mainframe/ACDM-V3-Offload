import sys
import torch
from safetensors import safe_open

model_path = "Test_model/moss_image_sft_int8_convrot.safetensors"

with safe_open(model_path, framework="pt", device="cpu") as f:
    for name in ["q", "k", "v", "o", "ffn_up_gate", "ffn_down"]:
        w = f.get_tensor(f"layers.10.proj.{name}.weight") # int8 tensor
        scale = f.get_tensor(f"layers.10.proj.{name}.weight_scale")
        
        print(f"--- Projection: {name} (Layer 10) ---")
        print(f"  Shape: {list(w.shape)}, dtype: {w.dtype}")
        print(f"  INT8 Min: {w.min().item()}, Max: {w.max().item()}")
        print(f"  INT8 Mean: {w.float().mean().item():.3f}, Std: {w.float().std().item():.3f}")
        
        # Check percentage of values in [-8, 7] (4-bit range)
        in_4bit = ((w >= -8) & (w <= 7)).float().mean().item() * 100.0
        in_int4_scaled = ((w >= -15) & (w <= 15)).float().mean().item() * 100.0
        print(f"  % in [-8, 7]: {in_4bit:.1f}%")
        print(f"  % in [-15, 15]: {in_int4_scaled:.1f}%")
        
        # Scale distribution
        print(f"  Scale shape: {list(scale.shape)}, min={scale.min():.6f}, max={scale.max():.6f}, mean={scale.mean():.6f}\n")
