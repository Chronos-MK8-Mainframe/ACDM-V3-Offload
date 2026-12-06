import sys
import torch
import numpy as np
from safetensors import safe_open

model_path = "Test_model/moss_image_sft_int8_convrot.safetensors"

with safe_open(model_path, framework="pt", device="cpu") as f:
    # Test on Layer 10 (representative core layer)
    for name in ["q", "o", "ffn_up_gate", "ffn_down"]:
        w_int8 = f.get_tensor(f"layers.10.proj.{name}.weight").float()
        scale = f.get_tensor(f"layers.10.proj.{name}.weight_scale").float()
        w_float = w_int8 * scale # true dequantized float weight
        
        m, k = w_float.shape
        frob_orig = torch.norm(w_float, p='fro').item()
        
        print(f"==================================================================")
        print(f"TESTING QUANTIZATION ON: Layer 10 proj.{name} [{m} x {k}]")
        print(f"==================================================================")

        # Method 1: Block-32 INT4 on dequantized float
        # Block size = 32
        for b_size in [32, 64]:
            w_blocked = w_float.view(-1, b_size)
            max_v = torch.max(torch.abs(w_blocked), dim=1, keepdim=True)[0] + 1e-8
            s_block = max_v / 7.0
            q_int4 = torch.clamp(torch.round(w_blocked / s_block), -8, 7)
            dequant_b = (q_int4 * s_block).view(m, k)
            
            cos_sim = torch.cosine_similarity(w_float.flatten(), dequant_b.flatten(), dim=0).item()
            err = (torch.norm(w_float - dequant_b, p='fro').item() / frob_orig) * 100.0
            
            # Storage: 4 bits per element + 1 FP16 scale per block
            bits_per_weight = 4.0 + (16.0 / b_size)
            bytes_total = (m * k * 4 // 8) + (m * k // b_size) * 2
            int8_bytes = m * k * 1
            savings = (1.0 - bytes_total / int8_bytes) * 100.0
            
            print(f"Block-{b_size:<2} INT4: Cosine Sim = {cos_sim*100:.3f}% | Rel Err = {err:.2f}% | Eff. Bits: {bits_per_weight:.2f} | Savings vs INT8: {savings:.1f}%")

        # Method 2: Direct 4-bit requantization of the INT8 matrix directly!
        # (w_int8 is already scaled. What if we pack 4-bit directly or scale int8?)
        w_int8_blocked = w_int8.view(-1, 32)
        max_int8 = torch.max(torch.abs(w_int8_blocked), dim=1, keepdim=True)[0] + 1e-8
        s_int8_b = max_int8 / 7.0
        q_int4_direct = torch.clamp(torch.round(w_int8_blocked / s_int8_b), -8, 7)
        dequant_direct = ((q_int4_direct * s_int8_b).view(m, k)) * scale
        
        cos_direct = torch.cosine_similarity(w_float.flatten(), dequant_direct.flatten(), dim=0).item()
        err_direct = (torch.norm(w_float - dequant_direct, p='fro').item() / frob_orig) * 100.0
        print(f"Direct INT8->INT4: Cosine Sim = {cos_direct*100:.3f}% | Rel Err = {err_direct:.2f}%")
        print()
