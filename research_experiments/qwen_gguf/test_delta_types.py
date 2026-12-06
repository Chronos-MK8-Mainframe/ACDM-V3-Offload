import gguf
import torch
import numpy as np

reader = gguf.GGUFReader("Test_model/qwen-image-2.1-UC-Q4_K_M.gguf")
tensor_map = {t.name: t for t in reader.tensors}

# Test on attn.to_q across Phase 2 (Blocks 4 to 25 = 22 blocks)
phase2_blocks = list(range(4, 26))
tensors = []
for b in phase2_blocks:
    t = tensor_map[f"transformer_blocks.{b}.attn.to_q.weight"]
    dequant = gguf.quants.dequantize(t.data, t.tensor_type) # [4096, 4096]
    tensors.append(dequant)

stack = np.stack(tensors)
X_anchor = stack.mean(axis=0)
residuals = stack - X_anchor

print("Testing different delta quantization types on Phase 2:")

for q_type in [gguf.GGMLQuantizationType.Q4_0, gguf.GGMLQuantizationType.Q4_1, gguf.GGMLQuantizationType.Q8_0]:
    sims = []
    errs = []
    for idx in range(3): # sample 3 blocks
        orig = stack[idx]
        res = residuals[idx]
        try:
            q_delta = gguf.quants.quantize(res, q_type)
            dequant_delta = gguf.quants.dequantize(q_delta, q_type)
            recon = X_anchor + dequant_delta
            
            orig_t = torch.from_numpy(orig)
            recon_t = torch.from_numpy(recon)
            sim = torch.cosine_similarity(orig_t.flatten(), recon_t.flatten(), dim=0).item()
            err = (torch.norm(orig_t - recon_t) / torch.norm(orig_t)).item() * 100.0
            sims.append(sim)
            errs.append(err)
        except Exception as e:
            print(f"Error for {q_type.name}: {e}")
            break
    if sims:
        print(f"  {q_type.name:<6} -> Cosine Sim: {np.mean(sims)*100:.3f}% | Rel Error: {np.mean(errs):.2f}%")
