import gguf
import numpy as np

reader = gguf.GGUFReader("Test_model/qwen-image-2.1-UC-Q4_K_M.gguf")

t = reader.get_tensor(6) # transformer_blocks.0.attn.to_k.weight
print(f"Tensor: {t.name}, shape={t.shape}, type={t.tensor_type.name}")

# Let's see how dequantize is called
dequant_val = gguf.quants.dequantize(t.data, t.tensor_type)
print(f"Dequantized shape: {dequant_val.shape}, dtype: {dequant_val.dtype}")
print(f"Min: {dequant_val.min():.5f}, Max: {dequant_val.max():.5f}, Mean: {dequant_val.mean():.5f}, Std: {dequant_val.std():.5f}")
