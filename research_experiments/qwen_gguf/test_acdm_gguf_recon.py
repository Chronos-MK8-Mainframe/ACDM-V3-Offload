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

stack = np.stack(tensors) # [22, 4096, 4096]
X_anchor = stack.mean(axis=0) # [4096, 4096]
residuals = stack - X_anchor

print(f"Phase 2 Anchor shape: {X_anchor.shape}, Residuals shape: {residuals.shape}")
print(f"Original std: {stack.std():.5f}, Residual std: {residuals.std():.5f}")

# Test Quantizing Residuals to Q4_0 (Block-32 INT4)
block_errors = []
block_sims = []

for idx, b in enumerate(phase2_blocks[:5]): # test first 5 blocks
    orig = stack[idx]
    res = residuals[idx]
    
    # Quantize residual with Q4_0
    q4_delta = gguf.quants.quantize(res, gguf.GGMLQuantizationType.Q4_0)
    # Dequantize residual
    dequant_delta = gguf.quants.dequantize(q4_delta, gguf.GGMLQuantizationType.Q4_0)
    
    recon = X_anchor + dequant_delta
    
    orig_t = torch.from_numpy(orig)
    recon_t = torch.from_numpy(recon)
    
    sim = torch.cosine_similarity(orig_t.flatten(), recon_t.flatten(), dim=0).item()
    err = (torch.norm(orig_t - recon_t) / torch.norm(orig_t)).item() * 100.0
    
    block_sims.append(sim)
    block_errors.append(err)
    print(f"Block {b:>2} | Cosine Sim: {sim*100:.3f}% | Rel Error: {err:.2f}%")

print(f"\nAverage Cosine Sim: {np.mean(block_sims)*100:.3f}%")
print(f"Average Rel Error:  {np.mean(block_errors):.2f}%")
