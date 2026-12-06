import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import gguf
from collections import Counter

model_path = "Test_model/qwen-image-2.1-UC-Q4_K_M.gguf"
print(f"Reading GGUF model: {model_path} ...\n")

reader = gguf.GGUFReader(model_path)

print("--- Header & Metadata ---")
print(f"Architecture: {reader.fields.get('general.architecture')}")
print(f"Total fields: {len(reader.fields)}")
for k, field in list(reader.fields.items())[:25]:
    val = field.contents
    val_str = str(val)
    if len(val_str) > 100:
        val_str = val_str[:100] + "..."
    print(f"  {k} = {val_str}")

print(f"\nTotal tensors: {len(reader.tensors)}")

type_counts = Counter()
total_elements = 0
for t in reader.tensors:
    type_counts[t.tensor_type.name] += 1
    numel = 1
    for s in t.shape:
        numel *= s
    total_elements += numel

print(f"Total elements across all tensors: {total_elements:,} ({total_elements/1e9:.2f}B)")
print("\nTensor types breakdown:")
for type_name, count in type_counts.most_common():
    print(f"  {type_name}: {count} tensors")

print("\nFirst 35 tensor names and shapes:")
for t in reader.tensors[:35]:
    print(f"  {t.name} -> shape: {t.shape}, type: {t.tensor_type.name}, size: {t.n_bytes / (1024**2):.2f} MB")

print("\nLast 15 tensor names and shapes:")
for t in reader.tensors[-15:]:
    print(f"  {t.name} -> shape: {t.shape}, type: {t.tensor_type.name}, size: {t.n_bytes / (1024**2):.2f} MB")
