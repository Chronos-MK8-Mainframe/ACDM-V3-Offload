import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import gguf
import torch
import numpy as np

model_path = "Test_model/qwen-image-2.1-UC-Q4_K_M.gguf"
print("==================================================================", flush=True)
print("ANALYZING QWEN-IMAGE-2.1 GGUF FOR ACDM COMPRESSION", flush=True)
print("==================================================================\n", flush=True)

reader = gguf.GGUFReader(model_path)
tensor_map = {t.name: t for t in reader.tensors}

num_blocks = 32
linear_targets = [
    ("attn.to_q.weight", "Self-Attention Q"),
    ("attn.to_k.weight", "Self-Attention K"),
    ("attn.to_v.weight", "Self-Attention V"),
    ("attn.to_out.0.weight", "Self-Attention Out"),
    ("img_mlp.gate_layer.weight", "MLP Gate"),
    ("img_mlp.proj.weight", "MLP Proj"),
    ("img_mlp.out.weight", "MLP Out"),
]

for suffix, desc in linear_targets:
    print(f"--- Analyzing: {desc} ({suffix}) across 32 blocks ---", flush=True)
    tensors = []
    for i in range(num_blocks):
        name = f"transformer_blocks.{i}.{suffix}"
        t = tensor_map[name]
        dequant = gguf.quants.dequantize(t.data, t.tensor_type) # numpy [m, k]
        tensors.append(torch.from_numpy(dequant).half()) # FP16 to keep memory light

    stack = torch.stack(tensors).float() # [32, m, k]
    n, m, k = stack.shape
    frob_orig = torch.norm(stack, p='fro', dim=(1, 2))
    total_frob_orig = torch.sqrt(torch.sum(frob_orig ** 2)).item()

    # 1. Consecutive cosine similarity
    flat = stack.view(n, -1)
    norms = torch.norm(flat, dim=1, keepdim=True)
    flat_normed = flat / (norms + 1e-8)
    sim_matrix = (flat_normed @ flat_normed.T).numpy()
    consec_sims = [sim_matrix[i, i+1] for i in range(n-1)]
    print(f"  Shape: [{m}, {k}] | Consecutive Sim: avg={np.mean(consec_sims):+.4f}, min={np.min(consec_sims):+.4f}, max={np.max(consec_sims):+.4f}", flush=True)

    # 2. Global Anchor Variance
    X_mean = stack.mean(dim=0)
    residuals = stack - X_mean
    total_frob_res = torch.sqrt(torch.sum(torch.norm(residuals, p='fro', dim=(1, 2)) ** 2)).item()
    var_exp = (1.0 - (total_frob_res**2) / (total_frob_orig**2)) * 100.0
    print(f"  Global Anchor Variance Captured: {var_exp:.2f}% (Rel Err: {total_frob_res/total_frob_orig*100:.2f}%)", flush=True)

    # 3. Dynamic range reduction
    std_orig = torch.std(stack).item()
    std_res = torch.std(residuals).item()
    print(f"  Weight std: orig={std_orig:.5f}, res={std_res:.5f} (Variance Reduction: {(1-(std_res/std_orig)**2)*100:.1f}%)", flush=True)

    # 4. Phase-Clustered Anchors: Phase 1 (0-3), Phase 2 (4-25, 22 core blocks), Phase 3 (26-31, 6 output blocks)
    phases = [list(range(0, 4)), list(range(4, 26)), list(range(26, 32))]
    phase_res_sq = 0.0
    for grp in phases:
        grp_stack = stack[grp]
        grp_mean = grp_stack.mean(dim=0)
        res = grp_stack - grp_mean
        phase_res_sq += torch.sum(torch.norm(res, p='fro', dim=(1,2))**2).item()
    phase_var = (1.0 - phase_res_sq / (total_frob_orig**2)) * 100.0
    print(f"  3-Phase Anchors Variance: {phase_var:.2f}%\n", flush=True)
    del stack, tensors, flat, flat_normed, residuals
