import numpy as np
import torch
from torch.utils.data import Dataset

class CustomDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x.to_numpy(dtype=np.float32), dtype=torch.float32)
        self.y = torch.tensor(y.to_numpy(), dtype=torch.long)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, index):
        return self.x[index], self.y[index]
