from pathlib import Path
import sys

import torch
from torch import nn
from torch.optim import Adam
import wandb

# Allow running this script from the repository root.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_preparation.create_dataframe import CreateDataFrame
from data_preparation.normalize import DataNormalizer
from models.MLP import MLP
from train import train_model, validate


SEED = 101
PROJECT = "nndl-mlp-covtype"
NORMALIZE_COLUMNS = [
    "Horizontal_Distance_To_Fire_Points", "Hillshade_3pm", "Hillshade_Noon",
    "Hillshade_9am", "Horizontal_Distance_To_Roadways",
    "Vertical_Distance_To_Hydrology", "Horizontal_Distance_To_Hydrology",
    "Slope", "Elevation", "Aspect",
]

SWEEP_CONFIG = {
    "method": "random",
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
    df_creator = CreateDataFrame(
        [str(ROOT / "data/covtype/covtype.csv")], [], [], False, "Cover_Type",
        0.8, 0.125, 0.2, SEED,
    )
    train_x, train_y, val_x, val_y, test_x, test_y = (
        df_creator.get_dataframe_train_val_test()
    )

    # Covertype labels are 1 through 7; NLLLoss expects 0 through 6.
    train_y = train_y - 1
    val_y = val_y - 1
    test_y = test_y - 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_dir = ROOT / "models/mlp_cov_type"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def sweep_run():
        with wandb.init() as run:
            config = run.config
            torch.manual_seed(SEED)
            normalizer = DataNormalizer(
                train_x, train_y, val_x, val_y, test_x, test_y,
                NORMALIZE_COLUMNS, config.batch_size,
            )
            train_loader, val_loader, _ = normalizer.get_dataloaders()
            model = MLP(
                num_hidden_layers=config.num_hidden_layers,
                input_dim=train_x.shape[1],
                output_dim=7,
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
            # train_model restores the checkpoint selected by early stopping.
            best_loss = validate(model, val_loader, loss_function, device)
            run.log({"best_validation_loss": best_loss})
            run.summary["checkpoint_path"] = str(checkpoint)

    sweep_id = wandb.sweep(SWEEP_CONFIG, project=PROJECT)
    wandb.agent(sweep_id, function=sweep_run, count=20)


if __name__ == "__main__":
    main()
