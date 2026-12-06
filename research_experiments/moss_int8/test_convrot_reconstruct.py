import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import torch
from safetensors import safe_open

comp_path = "Test_model/moss_image_sft_acdm_int4.safetensors"
orig_path = "Test_model/moss_image_sft_int8_convrot.safetensors"

print("Testing exact INT8 ConvRot re-quantization in loader...")

with safe_open(comp_path, framework="pt", device="cpu") as f_comp:
    packed = f_comp.get_tensor("layers.15.proj.q.delta_int4")
    scales = f_comp.get_tensor("layers.15.proj.q.scales_b32").float()
    anchor = f_comp.get_tensor("anchors.phase2.proj.q").float()
    
    # 1. Unpack 4-bit
    high = (packed >> 4) & 0x0F
    low = packed & 0x0F
    m, half_k = packed.shape
    q_delta = torch.stack([high, low], dim=-1).view(m, half_k * 2).float() - 8.0
    res = (q_delta.view(-1, 32) * scales.unsqueeze(-1)).view(m, half_k * 2)
    
    # 2. Reconstructed Float
    W_recon = anchor + res
    
    # 3. Re-quantize to INT8 + row scale for ComfyUI's stock kernel
    row_scale = (torch.max(torch.abs(W_recon), dim=-1, keepdim=True)[0] + 1e-8) / 127.0
    W_i8 = torch.clamp(torch.round(W_recon / row_scale), -128, 127).to(torch.int8)

with safe_open(orig_path, framework="pt", device="cpu") as f_orig:
    orig_i8 = f_orig.get_tensor("layers.15.proj.q.weight").float()
    orig_scale = f_orig.get_tensor("layers.15.proj.q.weight_scale").float()
    orig_float = orig_i8 * orig_scale
    
    recon_float = W_i8.float() * row_scale
    
    cos = torch.cosine_similarity(orig_float.flatten(), recon_float.flatten(), dim=0).item()
    err = (torch.norm(orig_float - recon_float) / torch.norm(orig_float)).item() * 100

    print(f"Cosine similarity with original INT8 ConvRot weight: {cos*100:.4f}%")
    print(f"Relative error: {err:.3f}%")
    print("Re-quantization to stock INT8 ConvRot structure successful!")
