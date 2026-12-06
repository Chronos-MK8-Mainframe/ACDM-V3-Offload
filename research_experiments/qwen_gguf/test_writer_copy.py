import gguf
import numpy as np

reader = gguf.GGUFReader("Test_model/qwen-image-2.1-UC-Q4_K_M.gguf")

# Look at reader.fields
print("Reader fields:")
for k, field in reader.fields.items():
    print(f"  {k}: types={field.types}, data={field.data}")

# Test GGUFWriter with raw tensor
writer = gguf.GGUFWriter("Test_model/test_writer.gguf", "qwen_image21")

# Add a float tensor
f_tensor = np.ones((64,), dtype=np.float32)
writer.add_tensor("test_f32", f_tensor)

# Add a Q4_0 quantized tensor
q4_bytes = gguf.quants.quantize(np.random.randn(32, 32).astype(np.float32), gguf.GGMLQuantizationType.Q4_0)
writer.add_tensor("test_q4_0", q4_bytes, raw_dtype=gguf.GGMLQuantizationType.Q4_0)

# Check if we can add an existing reader tensor directly:
t_orig = reader.get_tensor(0) # img_in.weight, BF16
print(f"\nt_orig: name={t_orig.name}, shape={t_orig.shape}, type={t_orig.tensor_type}, data shape={t_orig.data.shape}, dtype={t_orig.data.dtype}")

# Can we write t_orig.data with raw_dtype=t_orig.tensor_type?
writer.add_tensor("test_copied", t_orig.data, raw_dtype=t_orig.tensor_type)

writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()

# Verify reading back
r = gguf.GGUFReader("Test_model/test_writer.gguf")
for t in r.tensors:
    print(f"Read back: name={t.name}, shape={t.shape}, type={t.tensor_type.name}, n_bytes={t.n_bytes}")
