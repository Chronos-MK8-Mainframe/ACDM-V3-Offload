import gguf
import torch
import numpy as np

model_path = "Test_model/qwen-image-2.1-UC-ACDM-Q4_0.gguf"
reader = gguf.GGUFReader(model_path)

print(f"Testing dequantize on all {len(reader.tensors)} tensors in {model_path} ...")

errors = []
for idx, t in enumerate(reader.tensors):
    try:
        val = gguf.quants.dequantize(t.data, t.tensor_type)
        # Check conversion to torch
        tensor = torch.from_numpy(val)
    except Exception as e:
        errors.append((t.name, t.tensor_type.name, str(e)))

if errors:
    print(f"FAILED on {len(errors)} tensors:")
    for name, ttype, err in errors[:10]:
        print(f"  {name} ({ttype}): {err}")
else:
    print("SUCCESS: gguf.quants.dequantize and torch.from_numpy worked for 100% of all tensors!")
