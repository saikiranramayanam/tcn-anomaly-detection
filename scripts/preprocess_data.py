import os
import requests
import zipfile
import numpy as np
import pandas as pd
import glob

from sklearn.preprocessing import MinMaxScaler
import joblib

# ==========================================
# CONFIG
# ==========================================

DATA_DIR = "data/raw"
PROCESSED_DIR = "data/processed"

WINDOW_SIZE = 100

DATASET_URL = (
    "https://github.com/numenta/NAB/archive/refs/heads/master.zip"
)

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

# ==========================================
# DOWNLOAD DATASET
# ==========================================

zip_path = os.path.join(DATA_DIR, "nab.zip")

if not os.path.exists(zip_path):

    print("Downloading dataset...")

    response = requests.get(DATASET_URL)

    with open(zip_path, "wb") as f:
        f.write(response.content)

# ==========================================
# EXTRACT DATASET
# ==========================================

print("Extracting dataset...")

with zipfile.ZipFile(zip_path, "r") as zip_ref:
    zip_ref.extractall(DATA_DIR)

# ==========================================
# FIND CSV AUTOMATICALLY
# ==========================================

print("Searching for dataset file...")

csv_files = glob.glob(
    os.path.join(
        DATA_DIR,
        "**",
        "art_daily_jumpsup.csv"
    ),  
    recursive=True
)

if len(csv_files) == 0:
    raise FileNotFoundError(
        "Could not locate art_daily_small_noise.csv"
    )

csv_path = csv_files[0]

print("Found dataset at:")
print(csv_path)

# ==========================================
# LOAD DATA
# ==========================================

print("Loading dataset...")

df = pd.read_csv(csv_path)

print(df.head())

# ==========================================
# KEEP VALUE COLUMN
# ==========================================

data = df["value"].values.reshape(-1, 1)

print("Data shape:", data.shape)

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

split_idx = int(len(data) * 0.8)

train_data = data[:split_idx]
test_data = data[split_idx:]

# ==========================================
# NORMALIZATION
# ==========================================

print("Normalizing data...")

scaler = MinMaxScaler()

train_scaled = scaler.fit_transform(train_data)
test_scaled = scaler.transform(test_data)

joblib.dump(
    scaler,
    os.path.join(PROCESSED_DIR, "scaler.pkl")
)

# ==========================================
# WINDOWING
# ==========================================

def create_windows(data, window_size):

    windows = []

    for i in range(len(data) - window_size):
        windows.append(data[i:i + window_size])

    return np.array(windows)

print("Creating windows...")

train_windows = create_windows(
    train_scaled,
    WINDOW_SIZE
)

test_windows = create_windows(
    test_scaled,
    WINDOW_SIZE
)

print("Train windows:", train_windows.shape)
print("Test windows:", test_windows.shape)

# ==========================================
# SAVE FILES
# ==========================================

np.save(
    os.path.join(PROCESSED_DIR, "train.npy"),
    train_windows
)

np.save(
    os.path.join(PROCESSED_DIR, "test.npy"),
    test_windows
)

print("Preprocessing complete!")