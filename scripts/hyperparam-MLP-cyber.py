from pathlib import Path
import sys

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.optim import Adam
import wandb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_preparation.normalize import DataNormalizer
from models.MLP import MLP
from train import train_model, validate


SEED = 101
PROJECT = "nndl-mlp-cyber"
CATEGORICAL_COLUMNS = ["proto", "service", "state"]
DROP_COLUMNS = ["id", "attack_cat", "label"]

SWEEP_CONFIG = {
    "method": "bayes",
    "metric": {"name": "best_validation_loss", "goal": "minimize"},
    "parameters": {
        "num_hidden_layers": {"values": [1, 2, 4]},
        "hidden_layer_size": {"values": [64, 128, 256]},
        "dropout": {"values": [0.0, 0.1, 0.2]},
        "learning_rate": {"values": [0.0001, 0.0005, 0.001]},
        "weight_decay": {"values": [0.0, 0.0001]},
        "batch_size": {"values": [32, 64, 128]},
    },
}


def main():
    train_data = pd.read_csv(ROOT / "data/cyber/UNSW_NB15_training-set.csv")
    test_data = pd.read_csv(ROOT / "data/cyber/UNSW_NB15_testing-set.csv")
    train_data, val_data = train_test_split(
        train_data, test_size=0.2, stratify=train_data["label"], random_state=SEED,
    )
    train_y = train_data[["label"]]
    val_y = val_data[["label"]]
    test_y = test_data[["label"]]

    # Fit the set of one-hot columns on training data only.
    train_x = pd.get_dummies(
        train_data.drop(columns=DROP_COLUMNS), columns=CATEGORICAL_COLUMNS,
        dtype=float,
    )
    val_x = pd.get_dummies(
        val_data.drop(columns=DROP_COLUMNS), columns=CATEGORICAL_COLUMNS,
        dtype=float,
    ).reindex(columns=train_x.columns, fill_value=0)
    test_x = pd.get_dummies(
        test_data.drop(columns=DROP_COLUMNS), columns=CATEGORICAL_COLUMNS,
        dtype=float,
    ).reindex(columns=train_x.columns, fill_value=0)

    # Leave binary indicators untouched; scale other numeric inputs.
    numeric_columns = train_data.drop(
        columns=DROP_COLUMNS + CATEGORICAL_COLUMNS
    )
    normalize_columns = [
        column for column in numeric_columns
        if not numeric_columns[column].dropna().isin([0, 1]).all()
    ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_dir = ROOT / "models/mlp_cyber"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def sweep_run():
        with wandb.init() as run:
            config = run.config
            torch.manual_seed(SEED)
            normalizer = DataNormalizer(
                train_x, train_y, val_x, val_y, test_x, test_y,
                normalize_columns, config.batch_size,
            )
            train_loader, val_loader, _ = normalizer.get_dataloaders()
            model = MLP(
                num_hidden_layers=config.num_hidden_layers,
                input_dim=train_x.shape[1],
                output_dim=2,
                hidden_layer_size=config.hidden_layer_size,
                dropout=config.dropout,
            ).to(device)
            optimizer = Adam(
                model.parameters(), lr=config.learning_rate,
                weight_decay=config.weight_decay,
            )
            loss_function = nn.NLLLoss()
            checkpoint = checkpoint_dir / f"{run.id}.pt"
            train_model(
                model, train_loader, val_loader, 100, optimizer, loss_function,
                device, 5, 0.001, str(checkpoint),
                epoch_callback=lambda epoch, loss: run.log(
                    {"epoch": epoch, "validation_loss": loss}
                ),
            )
            run.log({"best_validation_loss": validate(
                model, val_loader, loss_function, device
            )})
            run.summary["checkpoint_path"] = str(checkpoint)

    sweep_id = wandb.sweep(SWEEP_CONFIG, project=PROJECT)
    wandb.agent(sweep_id, function=sweep_run, count=20)


if __name__ == "__main__":
    main()
