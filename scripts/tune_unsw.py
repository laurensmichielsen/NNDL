"""Bayesian UNSW tuning using the Covertype search spaces from 95c2a72."""
import argparse
import json
import math
import secrets
from pathlib import Path

import wandb
from sklearn.metrics import log_loss

from propose_unsw import propose
from unsw_sweep import MODELS, PROJECT, fit, prepare

SEED = 101
EPOCHS = {"mlp": 100, "ft": 30}
SPACES = {
    "mlp": {
        "num_hidden_layers": [2, 4, 6],
        "hidden_layer_size": [64, 128, 256],
        "dropout": [0.0, 0.1, 0.2],
        "learning_rate": [0.0001, 0.0005, 0.001],
        "weight_decay": [0.0, 0.0001],
        "batch_size": [128, 256, 512],
    },
    "ft": {
        "token_dim": [16, 32, 64],
        "num_heads": [2, 4],
        "num_layers": [1, 2, 3],
        "dropout": [0.0, 0.1, 0.2],
        "learning_rate": [0.0001, 0.0003, 0.001],
        "weight_decay": [0.0, 0.0001],
        "batch_size": [64, 128],
    },
    "xgb": {
        "n_estimators": [100, 300, 600],
        "max_depth": [4, 6, 8],
        "learning_rate": [0.03, 0.1, 0.2],
    },
}


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False))
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    parser.add_argument("--out", type=Path, default=Path("results/unsw_final"))
    parser.add_argument("--smoke", action="store_true", help="One small offline trial")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("Choose a positive trial count")
    name = args.model
    if name == "xgb":
        args.device = "cpu"
    elif args.device == "mps":
        import torch
        if not torch.backends.mps.is_available():
            parser.error("MPS unavailable. Use --device cpu.")
    directory = (args.out / "smoke" if args.smoke else args.out) / name
    directory.mkdir(parents=True, exist_ok=True)
    project = PROJECT
    metric = "validation_loss" if name == "xgb" else "best_validation_loss"
    sweep = {
        "method": "bayes",
        "metric": {"name": metric, "goal": "minimize"},
        "parameters": {key: {"values": values} for key, values in SPACES[name].items()},
    }
    x, y = prepare(SEED, args.smoke, tuning=name)
    config = dict(model=name, seed=SEED, train_size=len(y[0]), validation_size=len(y[1]), device=args.device)
    if name in EPOCHS:
        config["epochs"] = 1 if args.smoke else EPOCHS[name]
    winner = directory / "best_config.json"
    state = directory / "sweep.json"

    def trial(proposal, number):
        with wandb.init(project=project, config={**config, **proposal}, group=name,
                        job_type="tuning", name=f"{name}-tune-{number:02d}",
                        dir=str(directory.resolve()),
                        mode="offline" if args.smoke else "online") as run:
            params = {key: run.config[key] for key in SPACES[name]}
            path = directory / run.id
            checkpoint = path.with_suffix(".ubj" if name == "xgb" else ".pt")
            record = dict(config, model=name, run_id=run.id, params=params, smoke=args.smoke,
                          checkpoint=str(checkpoint), sweep_id=sweep_id,
                          scheduler="local-bayes")
            save(path.with_suffix(".json"), record)

            def log_epoch(epoch, loss):
                point = {"epoch": epoch, "validation_loss": loss}
                with path.with_suffix(".jsonl").open("a") as stream:
                    print(json.dumps(point, allow_nan=False), file=stream)
                run.log(point)

            if name == "xgb":
                model = fit(name, SEED, x, y, args.device, path, args.smoke, params)
                value = float(log_loss(y[1], model.predict_proba(x[1]), labels=model.classes_))
            else:
                value = fit(name, SEED, x, y, args.device, path, args.smoke, params,
                            epochs=config["epochs"], callback=log_epoch)
            if not math.isfinite(value) or not checkpoint.is_file():
                raise RuntimeError("Trial failed to produce a valid checkpoint")
            run.log({metric: value})
            run.summary["checkpoint_path"] = str(checkpoint)
        # Only count a trial once the W&B context exits successfully.
        record[metric] = value
        save(path.with_suffix(".json"), record)
        if not winner.exists() or value < json.loads(winner.read_text())[metric]:
            save(winner, record)
        print(f"{name} {run.id} {metric}={value:.6f}", flush=True)

    if args.smoke:
        config.update({key: values[0] for key, values in SPACES[name].items()})
        if name == "xgb":
            config["n_estimators"] = 3
        sweep_id = "smoke"
        trial({}, 1)
        return

    if state.exists():
        saved = json.loads(state.read_text())
        if saved["sweep"] != sweep or saved["config"] != config:
            parser.error("Settings differ from saved sweep. Choose a fresh --out directory.")
        sweep_id = saved["id"]
    else:
        sweep_id = secrets.token_hex(4)
        save(state, dict(id=sweep_id, project=project, sweep=sweep, config=config))

    def completed():
        records = []
        for file in directory.glob("*.json"):
            if file in (state, winner):
                continue
            record = json.loads(file.read_text())
            if record.get("sweep_id") == sweep_id and metric in record:
                records.append(record)
        return records

    for index in range(len(completed()), args.count):
        params = propose(SPACES[name], completed(), metric, SEED)
        trial(params, index + 1)
    records = completed()
    if len(records) < args.count:
        raise RuntimeError(f"Only {len(records)} trials finished. Check W&B and rerun to resume.")
    save(winner, min(records, key=lambda r: r[metric]))
    print(f"Selected {winner}", flush=True)


if __name__ == "__main__":
    main()
