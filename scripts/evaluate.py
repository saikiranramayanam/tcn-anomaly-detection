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

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from scipy.stats import genpareto
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import TimeSeriesDataset
from src.model import TCNAutoencoder

# ==========================================
# CONFIG
# ==========================================

TEST_PATH = "data/processed/test.npy"

MODEL_PATH = "models/tcn_autoencoder.pth"

RESULTS_DIR = "results"

BATCH_SIZE = 64

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

os.makedirs(RESULTS_DIR, exist_ok=True)

# ==========================================
# LOAD DATA
# ==========================================

print("Loading test dataset...")

dataset = TimeSeriesDataset(TEST_PATH)

dataloader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

sample = dataset[0]

input_channels = sample.shape[0]

# ==========================================
# LOAD MODEL
# ==========================================

print("Loading trained model...")

model = TCNAutoencoder(
    input_channels=input_channels
)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )
)

model = model.to(DEVICE)

model.eval()

print("Model loaded successfully!")

# ==========================================
# RECONSTRUCTION ERRORS
# ==========================================

criterion = nn.MSELoss(
    reduction="none"
)

all_errors = []

print("Generating reconstructions...")

with torch.no_grad():

    for batch in tqdm(dataloader):

        batch = batch.to(DEVICE)

        reconstruction = model(batch)

        # ==========================
        # PER-TIMESTEP ERROR
        # ==========================

        error = criterion(
            reconstruction,
            batch
        )

        # mean over channels + sequence
        error = error.mean(
            dim=(1, 2)
        )

        error = error.cpu().numpy()

        all_errors.extend(error)

all_errors = np.array(all_errors)

print("Total scores:", len(all_errors))

# ==========================================
# EMA SMOOTHING
# ==========================================

print("Applying EMA smoothing...")

smoothed_errors = (
    pd.Series(all_errors)
    .ewm(span=10)
    .mean()
    .values
)

# ==========================================
# PERCENTILE THRESHOLD
# ==========================================

print("Applying percentile threshold...")

percentile_threshold = np.percentile(
    smoothed_errors,
    99
)

percentile_indices = np.where(
    smoothed_errors > percentile_threshold
)[0]

# ==========================================
# POT THRESHOLD
# ==========================================

print("Applying POT threshold...")

initial_threshold = np.percentile(
    smoothed_errors,
    90
)

excesses = (
    smoothed_errors[
        smoothed_errors > initial_threshold
    ] - initial_threshold
)

shape, loc, scale = genpareto.fit(excesses)

pot_threshold = (
    initial_threshold +
    genpareto.ppf(
        0.95,
        shape,
        loc=loc,
        scale=scale
    )
)

pot_indices = np.where(
    smoothed_errors >= pot_threshold * 0.9
)[0]

# ==========================================
# SAVE ANOMALY SCORES
# ==========================================

print("Saving anomaly scores...")

scores_df = pd.DataFrame({

    "timestamp": np.arange(
        len(all_errors)
    ),

    "raw_error": all_errors,

    "smoothed_error": smoothed_errors
})

scores_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "anomaly_scores.csv"
    ),
    index=False
)

# ==========================================
# SAVE PERCENTILE ANOMALIES
# ==========================================

percentile_df = pd.DataFrame({

    "timestamp": percentile_indices,

    "anomaly_score":
    smoothed_errors[
        percentile_indices
    ]
})

percentile_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "anomalies_percentile.csv"
    ),
    index=False
)

# ==========================================
# SAVE POT ANOMALIES
# ==========================================

pot_df = pd.DataFrame({

    "timestamp": pot_indices,

    "anomaly_score":
    smoothed_errors[
        pot_indices
    ]
})

pot_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "anomalies_pot.csv"
    ),
    index=False
)

# ==========================================
# SUMMARY
# ==========================================

print("\nEvaluation Complete!")

print(
    f"Percentile anomalies: "
    f"{len(percentile_indices)}"
)

print(
    f"POT anomalies: "
    f"{len(pot_indices)}"
)

print(
    f"Percentile threshold: "
    f"{percentile_threshold:.6f}"
)

print(
    f"POT threshold: "
    f"{pot_threshold:.6f}"
)