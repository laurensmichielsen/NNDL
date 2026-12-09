"""Time one Covertype MLP training epoch for each batch size."""

from pathlib import Path
import sys
from time import perf_counter

import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_preparation.create_dataframe import CreateDataFrame
from data_preparation.normalize import DataNormalizer
from models.MLP import MLP
from train import train_one_epoch


def main():
    seed = 101
    creator = CreateDataFrame(
        [str(ROOT / "data/covtype/covtype.csv")], [], [], False,
        "Cover_Type", 0.8, 0.125, 0.2, seed,
    )
    train_x, train_y, val_x, val_y, test_x, test_y = creator.get_dataframe_train_val_test()
    columns = [
        "Horizontal_Distance_To_Fire_Points", "Hillshade_3pm", "Hillshade_Noon",
        "Hillshade_9am", "Horizontal_Distance_To_Roadways",
        "Vertical_Distance_To_Hydrology", "Horizontal_Distance_To_Hydrology",
        "Slope", "Elevation", "Aspect",
    ]
    normalizer = DataNormalizer(
        train_x, train_y - 1, val_x, val_y - 1, test_x, test_y - 1, columns, 128,
    )
    train_loader, _, _ = normalizer.get_dataloaders()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; training rows: {len(train_loader.dataset):,}", flush=True)
    print("Timing training only; data preparation and validation are excluded.", flush=True)

    for batch_size in (256, 512):
        torch.manual_seed(seed)
        loader = DataLoader(train_loader.dataset, batch_size=batch_size, shuffle=True)
        model = MLP(4, train_x.shape[1], 7, 128, dropout=0.0).to(device)
        optimizer = Adam(model.parameters(), lr=0.001, weight_decay=0.0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = perf_counter()
        train_one_epoch(model, loader, optimizer, nn.NLLLoss(), device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = perf_counter() - start
        print(f"Batch size {batch_size}: {elapsed:.2f} seconds ({len(loader):,} batches)", flush=True)


if __name__ == "__main__":
    main()
