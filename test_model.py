import torch

from src.model import TCNAutoencoder

# ==========================================
# CREATE DUMMY INPUT
# ==========================================

x = torch.randn(64, 1, 100)

# ==========================================
# MODEL
# ==========================================

model = TCNAutoencoder(
    input_channels=1
)

# ==========================================
# FORWARD PASS
# ==========================================

output = model(x)

print("Input shape :", x.shape)
print("Output shape:", output.shape)
total_params = sum(
    p.numel()
    for p in model.parameters()
)

print("Total Parameters:", total_params)