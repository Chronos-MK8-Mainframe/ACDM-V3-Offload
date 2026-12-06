import sys
import time
import torch
import numpy as np
from safetensors import safe_open

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

torch.set_num_threads(8)

model_path = "Test_model/moss_image_sft_int8_convrot.safetensors"
print("==================================================================", flush=True)
print("ANALYZING MOSS-IMAGE-SFT INT8 CONVROT ARCHITECTURE", flush=True)
print("==================================================================\n", flush=True)

num_layers = 42

with safe_open(model_path, framework="pt", device="cpu") as f:
    for name in ["q", "k", "v", "o", "ffn_down"]:
        t0 = time.time()
        print(f"--- Analyzing Projection: {name} across 42 layers ---", flush=True)
        tensors = []
        for i in range(num_layers):
            w = f.get_tensor(f"layers.{i}.proj.{name}.weight").to(torch.float32)
            s = f.get_tensor(f"layers.{i}.proj.{name}.weight_scale").to(torch.float32)
            dequant = (w * s).half() # store in FP16 to save RAM
            tensors.append(dequant)

        stack = torch.stack(tensors).float() # [42, m, k]
        n, m, k = stack.shape
        raw_fp16_mb = n * m * k * 2 / (1024**2)
        int8_mb = n * m * k * 1 / (1024**2)
        print(f"  Shape: [{m}, {k}] | Uncompressed FP16: {raw_fp16_mb:.1f} MB | Current INT8: {int8_mb:.1f} MB", flush=True)

        # 1. Cosine similarity between consecutive layers
        flat = stack.view(n, -1)
        norms = torch.norm(flat, dim=1, keepdim=True)
        flat_normed = flat / (norms + 1e-8)
        sim_matrix = (flat_normed @ flat_normed.T).numpy()
        consec_sims = [sim_matrix[i, i+1] for i in range(n-1)]
        avg_consec = np.mean(consec_sims)
        min_consec = np.min(consec_sims)
        max_consec = np.max(consec_sims)
        print(f"  Consecutive similarity: avg={avg_consec:+.4f}, min={min_consec:+.4f}, max={max_consec:+.4f}", flush=True)

        # 2. Global Mean Variance Captured
        X_mean = stack.mean(dim=0)
        frob_orig = torch.norm(stack, p='fro', dim=(1, 2))
        total_frob_orig = torch.sqrt(torch.sum(frob_orig ** 2)).item()
        residuals = stack - X_mean
        total_frob_res = torch.sqrt(torch.sum(torch.norm(residuals, p='fro', dim=(1, 2)) ** 2)).item()
        var_explained = (1.0 - (total_frob_res**2) / (total_frob_orig**2)) * 100.0
        rel_error = (total_frob_res / total_frob_orig) * 100.0
        print(f"  Global Anchor Variance Captured: {var_explained:.2f}% (Rel Err: {rel_error:.2f}%)", flush=True)

        # 3. Dynamic range: std of original vs std of residuals
        std_orig = torch.std(stack).item()
        std_res = torch.std(residuals).item()
        print(f"  Weight std: orig={std_orig:.5f}, residual={std_res:.5f} (Reduction: {(1 - (std_res/std_orig)**2)*100:.1f}%)", flush=True)

        # 4. Phase clustering: Phase 1 (0-3), Phase 2 (4-35), Phase 3 (36-41)
        phases = [list(range(0, 4)), list(range(4, 36)), list(range(36, 42))]
        total_phase_res_sq = 0.0
        for grp in phases:
            grp_stack = stack[grp]
            grp_mean = grp_stack.mean(dim=0)
            res = grp_stack - grp_mean
            total_phase_res_sq += torch.sum(torch.norm(res, p='fro', dim=(1,2))**2).item()
        phase_var = (1.0 - total_phase_res_sq / (total_frob_orig**2)) * 100.0
        print(f"  3-Phase Anchors Variance Captured: {phase_var:.2f}%\n", flush=True)
        del stack, tensors, flat, flat_normed, residuals
