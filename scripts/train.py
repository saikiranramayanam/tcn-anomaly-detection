import sys
import os

sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            ".."
        )
    )
)

import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import TimeSeriesDataset
from src.model import TCNAutoencoder

# ==========================================
# CONFIG
# ==========================================

TRAIN_PATH = "data/processed/train.npy"

MODEL_DIR = "models"
RESULTS_DIR = "results"

BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ==========================================
# LOAD DATASET
# ==========================================

print("Loading dataset...")

dataset = TimeSeriesDataset(TRAIN_PATH)

dataloader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

print("Dataset size:", len(dataset))

# ==========================================
# MODEL
# ==========================================

sample = dataset[0]

input_channels = sample.shape[0]

model = TCNAutoencoder(
    input_channels=input_channels
)

model = model.to(DEVICE)

print(model)

# ==========================================
# LOSS + OPTIMIZER
# ==========================================

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# ==========================================
# TRAINING LOOP
# ==========================================

best_loss = float("inf")

train_losses = []

print("Starting training...")

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0

    progress_bar = tqdm(
        dataloader,
        desc=f"Epoch {epoch+1}/{EPOCHS}"
    )

    for batch in progress_bar:

        batch = batch.to(DEVICE)

        # ==========================
        # FORWARD PASS
        # ==========================

        reconstruction = model(batch)

        loss = criterion(
            reconstruction,
            batch
        )

        # ==========================
        # BACKPROPAGATION
        # ==========================

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        progress_bar.set_postfix(
            loss=loss.item()
        )

    # ==========================
    # EPOCH LOSS
    # ==========================

    epoch_loss = running_loss / len(dataloader)

    train_losses.append(epoch_loss)

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Loss: {epoch_loss:.6f}"
    )

    # ==========================
    # SAVE BEST MODEL
    # ==========================

    if epoch_loss < best_loss:

        best_loss = epoch_loss

        save_path = os.path.join(
            MODEL_DIR,
            "tcn_autoencoder.pth"
        )

        torch.save(
            model.state_dict(),
            save_path
        )

        print(
            f"Best model saved to {save_path}"
        )

# ==========================================
# TRAINING COMPLETE
# ==========================================

print("Training complete!")

print("Best Loss:", best_loss)

# ==========================================
# SAVE TRAINING LOSSES
# ==========================================

loss_df = pd.DataFrame({

    "epoch": list(
        range(1, EPOCHS + 1)
    ),

    "loss": train_losses
})

loss_path = os.path.join(
    RESULTS_DIR,
    "training_loss.csv"
)

loss_df.to_csv(
    loss_path,
    index=False
)

print(
    f"Training loss saved to {loss_path}"
)