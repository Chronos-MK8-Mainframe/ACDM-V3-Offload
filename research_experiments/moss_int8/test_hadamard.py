import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import torch
from safetensors import safe_open

def get_hadamard_matrix(n=256):
    H = torch.tensor([[1.0]], dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / (n ** 0.5)

H256 = get_hadamard_matrix(256)

def unrotate_hadamard(tensor_2d, group_size=256):
    out_dim, in_dim = tensor_2d.shape
    num_groups = in_dim // group_size
    reshaped = tensor_2d.view(out_dim, num_groups, group_size)
    unrotated = torch.einsum('omg,gh->omh', reshaped, H256).contiguous()
    return unrotated.view(out_dim, in_dim)

model_path = "Test_model/moss_image_sft_int8_convrot.safetensors"

with safe_open(model_path, framework="pt", device="cpu") as f:
    w0 = f.get_tensor("layers.0.proj.q.weight").float() * f.get_tensor("layers.0.proj.q.weight_scale").float()
    w1 = f.get_tensor("layers.1.proj.q.weight").float() * f.get_tensor("layers.1.proj.q.weight_scale").float()
    w2 = f.get_tensor("layers.2.proj.q.weight").float() * f.get_tensor("layers.2.proj.q.weight_scale").float()

    print(f"Layer 0 shape: {w0.shape}")
    cos_rot = torch.cosine_similarity(w0.flatten(), w1.flatten(), dim=0).item()
    print(f"Rotated (current) Layer 0 to 1 Cosine Sim: {cos_rot:+.5f}")

    u0 = unrotate_hadamard(w0)
    u1 = unrotate_hadamard(w1)
    cos_unrot = torch.cosine_similarity(u0.flatten(), u1.flatten(), dim=0).item()
    print(f"Unrotated Layer 0 to 1 Cosine Sim:        {cos_unrot:+.5f}")

    # Check unrotated distribution
    print(f"\nRotated   w0: min={w0.min():.4f}, max={w0.max():.4f}, std={w0.std():.4f}")
    print(f"Unrotated u0: min={u0.min():.4f}, max={u0.max():.4f}, std={u0.std():.4f}")

    # Also check if random sign flips were used: let's inspect diagonal of H or check comfy-quants
