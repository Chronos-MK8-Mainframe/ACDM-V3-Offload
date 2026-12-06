import gguf
import numpy as np

reader = gguf.GGUFReader("Test_model/qwen-image-2.1-UC-Q4_K_M.gguf")

for t in reader.tensors[:5]:
    print(f"Tensor: {t.name}, shape={t.shape}, type={t.tensor_type.name}")
    print(f"  raw data type={type(t.data)}, dtype={t.data.dtype}, shape={t.data.shape}, n_bytes={t.n_bytes}")

# Check if gguf has dequantize utilities
print("\nChecking gguf module attributes:")
quants_attrs = [a for a in dir(gguf) if 'quant' in a.lower() or 'dequant' in a.lower()]
print("Quant attrs in gguf:", quants_attrs)
