import numpy as np
import torch
from torch.utils.data import Dataset

class TimeSeriesDataset(Dataset):

    def __init__(self, file_path):

        self.data = np.load(file_path)

    def __len__(self):

        return len(self.data)

    def __getitem__(self, idx):

        sample = self.data[idx]

        sample = torch.tensor(sample, dtype=torch.float32)

        # convert to (channels, sequence)
        sample = sample.permute(1, 0)

        return sample