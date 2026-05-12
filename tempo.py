from src.dataset import TimeSeriesDataset

dataset = TimeSeriesDataset("data/processed/train.npy")

sample = dataset[0]

print(sample.shape)