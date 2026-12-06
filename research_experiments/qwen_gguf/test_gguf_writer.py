import gguf
import numpy as np

writer = gguf.GGUFWriter("Test_model/test_output.gguf", "qwen_image21")

# Add some metadata
writer.add_string("acdm.version", "1.0")
writer.add_string("acdm.description", "Anchor-Compressed Delta Model for Qwen-Image-2.1")
writer.add_uint32("acdm.num_blocks", 32)

# Add a test tensor
dummy = np.zeros((10, 10), dtype=np.float32)
writer.add_tensor("test.weight", dummy)

writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()

print("GGUF test write successful!")

# Read it back
r = gguf.GGUFReader("Test_model/test_output.gguf")
print("Read back fields:", len(r.fields), "tensors:", len(r.tensors))
for f in r.fields:
    print("  Field:", f)
for t in r.tensors:
    print("  Tensor:", t.name, t.shape, t.tensor_type.name)
