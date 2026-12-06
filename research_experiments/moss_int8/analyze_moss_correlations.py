import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import torch
import numpy as np
from safetensors import safe_open

model_path = "Test_model/moss_image_sft_int8_convrot.safetensors"
print("Analyzing inter-layer correlation across all 42 layers of moss_image_sft (5.08B params)...\n")

with safe_open(model_path, framework="pt", device="cpu") as f:
    num_layers = 42
    
    # Let's inspect 'layers.{i}.proj.q' across all 42 layers
    # Dequantize: W = int8_weight * weight_scale
    q_weights = []
    for i in range(num_layers):
        w_i8 = f.get_tensor(f"layers.{i}.proj.q.weight").float()
        s = f.get_tensor(f"layers.{i}.proj.q.weight_scale").float()
        w = w_i8 * s
        q_weights.append(w)
        
    stack = torch.stack(q_weights) # [42, 3072, 3072]
    n, m, k = stack.shape
    
    # Measure consecutive cosine similarities
    flat = stack.view(n, -1)
    norms = torch.norm(flat, dim=1, keepdim=True)
    flat_normed = flat / (norms + 1e-8)
    sims = (flat_normed @ flat_normed.T).numpy()
    consec_sims = [sims[i, i+1] for i in range(n-1)]
    
    print("Consecutive Layer Cosine Similarities (proj.q across 42 layers):")
    print(f"Mean consecutive similarity: {np.mean(consec_sims):.4f} (Min: {np.min(consec_sims):.4f}, Max: {np.max(consec_sims):.4f})")
    print("\nSample transitions:")
    for i in [0, 5, 10, 15, 20, 25, 30, 35, 40]:
        if i < n-1:
            print(f"  Layer {i:>2} -> Layer {i+1:>2} | Sim: {consec_sims[i]:+.4f}")

    # Check Variance explained by Global Mean
    X_mean = stack.mean(dim=0)
    total_frob_orig = torch.sqrt(torch.sum(torch.norm(stack, p='fro', dim=(1,2))**2)).item()
    residuals = stack - X_mean
    total_frob_res = torch.sqrt(torch.sum(torch.norm(residuals, p='fro', dim=(1,2))**2)).item()
    var_exp = (1.0 - (total_frob_res**2) / (total_frob_orig**2)) * 100.0
    print(f"\nVariance explained by single Global Anchor across all 42 layers: {var_exp:.2f}%")
    
    # Check 4-Phase Anchors (e.g. 4 chunks of ~10 layers)
    chunk_size = 10
    total_chunk_res_sq = 0.0
    for c in range(4):
        c_stack = stack[c*chunk_size : (c+1)*chunk_size]
        c_mean = c_stack.mean(dim=0)
        c_res = c_stack - c_mean
        total_chunk_res_sq += torch.sum(torch.norm(c_res, p='fro', dim=(1,2))**2).item()
    chunk_var_exp = (1.0 - total_chunk_res_sq / (total_frob_orig**2)) * 100.0
    print(f"Variance explained by 4 Phase Anchors: {chunk_var_exp:.2f}%")
