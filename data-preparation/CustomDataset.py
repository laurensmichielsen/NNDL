from torch.utils.data import Dataset

class CustomDataset(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y
        print(y.__class__)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, index):
        return self.x.iloc[index, :].to_numpy(), self.y.iloc[index, :].to_numpy()