import gguf

reader = gguf.GGUFReader("Test_model/qwen-image-2.1-UC-Q4_K_M.gguf")

non_blocks = []
block_names = set()

for t in reader.tensors:
    if not t.name.startswith("transformer_blocks."):
        non_blocks.append((t.name, t.shape, t.tensor_type.name, t.n_bytes / (1024**2)))
    else:
        # e.g. transformer_blocks.0.attn.to_q.weight -> attn.to_q.weight
        parts = t.name.split('.')
        block_names.add('.'.join(parts[2:]))

print("Non-block tensors:")
for name, shape, ttype, mb in non_blocks:
    print(f"  {name} -> shape: {shape}, type: {ttype}, {mb:.2f} MB")

print("\nTensors per transformer block:")
for bn in sorted(list(block_names)):
    print(f"  {bn}")
