import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import torch
from safetensors import safe_open

model_path = "Test_model/moss_image_sft_int8_convrot.safetensors"
print("Testing ACDM on MOSS Image SFT (ConvRot INT8) ...\n")

with safe_open(model_path, framework="pt", device="cpu") as f:
    # Test on Core Layers (Layers 5 to 35: 31 layers)
    core_layers = list(range(5, 36))
    
    # Let's test on 'proj.q' (3072 x 3072)
    q_weights = []
    for l in core_layers:
        w_i8 = f.get_tensor(f"layers.{l}.proj.q.weight").float()
        s = f.get_tensor(f"layers.{l}.proj.q.weight_scale").float()
        q_weights.append(w_i8 * s)
        
    stack_Q = torch.stack(q_weights) # [31, 3072, 3072]
    anchor_Q = stack_Q.mean(dim=0)
    residuals_Q = stack_Q - anchor_Q
    
    # Target: Layer 15
    idx_target = 10 # corresponds to Layer 15
    orig_w = stack_Q[idx_target]
    res_w = residuals_Q[idx_target]
    
    # Block-32 INT4 Quantization of residual
    b_size = 32
    res_blocked = res_w.view(-1, b_size)
    scale_b = torch.max(torch.abs(res_blocked), dim=1, keepdim=True)[0] + 1e-8
    scales = scale_b / 7.0
    q_blocked = torch.clamp(torch.round(res_blocked / scales), -8, 7)
    res_recon = (q_blocked * scales).view_as(res_w)
    w_recon = anchor_Q + res_recon
    
    err_q = (torch.norm(orig_w - w_recon) / torch.norm(orig_w)).item() * 100
    cos_q = torch.cosine_similarity(orig_w.flatten(), w_recon.flatten(), dim=0).item() * 100
    
    print(f"Layer 15 'proj.q' (3072x3072):")
    print(f"  ACDM INT4 Reconstruction Error: {err_q:.3f}%")
    print(f"  Cosine Similarity:              {cos_q:.4f}%")
    
    # Test on 'proj.ffn_up_gate' (16384 x 3072 - huge matrix!)
    ffn_weights = []
    for l in core_layers[:10]: # test 10 layers for memory
        w_i8 = f.get_tensor(f"layers.{l}.proj.ffn_up_gate.weight").float()
        s = f.get_tensor(f"layers.{l}.proj.ffn_up_gate.weight_scale").float()
        ffn_weights.append(w_i8 * s)
    stack_FFN = torch.stack(ffn_weights)
    anchor_FFN = stack_FFN.mean(dim=0)
    res_ffn = stack_FFN[5] - anchor_FFN
    
    res_ffn_blocked = res_ffn.view(-1, b_size)
    scales_ffn = (torch.max(torch.abs(res_ffn_blocked), dim=1, keepdim=True)[0] + 1e-8) / 7.0
    q_ffn_blocked = torch.clamp(torch.round(res_ffn_blocked / scales_ffn), -8, 7)
    recon_ffn = anchor_FFN + (q_ffn_blocked * scales_ffn).view_as(res_ffn)
    
    err_ffn = (torch.norm(stack_FFN[5] - recon_ffn) / torch.norm(stack_FFN[5])).item() * 100
    cos_ffn = torch.cosine_similarity(stack_FFN[5].flatten(), recon_ffn.flatten(), dim=0).item() * 100
    
    print(f"\nLayer 10 'proj.ffn_up_gate' (16384x3072 - 50.3M params):")
    print(f"  ACDM INT4 Reconstruction Error: {err_ffn:.3f}%")
    print(f"  Cosine Similarity:              {cos_ffn:.4f}%")
