"""Tune the FT-Transformer on the clean split used by the noise sweep."""

import argparse
import json

import torch
from torch import nn
from torch.optim import Adam
import wandb

from noise_sweep import ROOT, DataNormalizer, build_model, load_splits, prepare_frames
from train import train_model, validate


SEED = 101
SWEEP_CONFIG = {
    "method": "bayes",
    "metric": {"name": "best_validation_loss", "goal": "minimize"},
    "parameters": {
        "token_dim": {"values": [16, 32, 64]},
        "num_heads": {"values": [2, 4]},
        "num_layers": {"values": [1, 2, 3]},
        "dropout": {"values": [0.0, 0.1, 0.2]},
        "learning_rate": {"values": [0.0001, 0.0003, 0.001]},
        "weight_decay": {"values": [0.0, 0.0001]},
        "batch_size": {"values": [64, 128]},
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["covtype", "cyber", "miniboone"], default="covtype")
    parser.add_argument("--count", type=int, default=10, help="Number of W&B trials")
    parser.add_argument("--epochs", type=int, default=30, help="Maximum epochs per trial")
    args = parser.parse_args()
    if args.count < 1 or args.epochs < 1:
        parser.error("--count and --epochs must both be positive")

    settings = json.loads((ROOT / "scripts/noise_config.json").read_text(encoding="utf-8"))
    splits = load_splits(args.dataset, settings["sizes"][args.dataset], SEED)
    features, labels, columns = prepare_frames(splits, args.dataset)
    del splits
    n_classes = labels[0].iloc[:, 0].nunique()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    project = f"nndl-ft-transformer-{args.dataset}"
    checkpoint_dir = ROOT / "models" / f"ft_transformer_{args.dataset}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def sweep_run():
        with wandb.init(project=project, config={"seed": SEED, "epochs": args.epochs}) as run:
            params = run.config
            torch.manual_seed(SEED)
            normalizer = DataNormalizer(
                features[0], labels[0], features[1], labels[1], features[2], labels[2],
                columns, params["batch_size"],
            )
            train_loader, val_loader, _ = normalizer.get_dataloaders(shuffle_test=False)
            model = build_model("ft_transformer", normalizer.train_x, n_classes, params, SEED, device)
            loss = nn.CrossEntropyLoss()
            optimizer = Adam(model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"])
            checkpoint = checkpoint_dir / f"{run.id}.pt"
            train_model(
                model, train_loader, val_loader, args.epochs, optimizer, loss, device,
                patience=5, min_delta=0.001, save_path=checkpoint,
                epoch_callback=lambda epoch, value: run.log({"epoch": epoch, "validation_loss": value}),
            )
            run.log({"best_validation_loss": validate(model, val_loader, loss, device)})
            run.summary["checkpoint_path"] = str(checkpoint)

    sweep_id = wandb.sweep(SWEEP_CONFIG, project=project)
    wandb.agent(sweep_id, project=project, function=sweep_run, count=args.count)


if __name__ == "__main__":
    main()
