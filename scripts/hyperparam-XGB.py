"""Tune Covertype XGBoost on clean validation data and export the winning noise config."""

import argparse
import json

from sklearn.metrics import log_loss
import wandb

from noise_sweep import ROOT, load_splits, prepare_frames
from models.XGB import build_xgb


PROJECT = "nndl-xgb-covtype"
SEED = 101
SWEEP = {
    "method": "bayes",
    "metric": {"name": "validation_loss", "goal": "minimize"},
    "parameters": {
        "n_estimators": {"values": [100, 300, 600]},
        "max_depth": {"values": [4, 6, 8]},
        "learning_rate": {"values": [0.03, 0.1, 0.2]},
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=10, help="Number of W&B trials")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")

    reference = json.loads((ROOT / "scripts/noise_config.json").read_text(encoding="utf-8"))
    sizes = reference["sizes"]["covtype"]
    splits = load_splits("covtype", sizes, SEED)
    features, labels, _ = prepare_frames(splits[:2], "covtype")
    train_y, val_y = (frame.iloc[:, 0] for frame in labels)
    sweep_id = wandb.sweep(SWEEP, project=PROJECT)
    directory = ROOT / "results/xgb_tuning"
    directory.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    def trial():
        nonlocal best_loss
        with wandb.init(project=PROJECT, config={"seed": SEED}) as run:
            params = {key: run.config[key] for key in SWEEP["parameters"]}
            model = build_xgb(train_y.nunique(), seed=SEED, **params).set_params(n_jobs=4)
            model.fit(features[0], train_y)
            loss = log_loss(val_y, model.predict_proba(features[1]), labels=model.classes_)
            run.log({"validation_loss": loss})
            if loss < best_loss:
                checkpoint = directory / f"{run.id}.ubj"
                model.save_model(checkpoint)
                config = {
                    "datasets": ["covtype"], "models": ["xgboost"], "seeds": [101, 102, 103],
                    "mechanisms": ["mcar"], "encodings": ["zero"],
                    "regimes": ["dirty_train", "dirty_inference"],
                    "severities": reference["severities"], "sizes": {"covtype": sizes},
                    "groups": {"covtype": reference["groups"]["covtype"]},
                    "hyperparameters": {"xgboost": params},
                    "clean_checkpoints": {"covtype": {str(SEED): {"xgboost": {
                        "zero": checkpoint.relative_to(ROOT).as_posix()
                    }}}},
                    "output_dir": f"results/xgb_covtype_zero_train_or_test/{sweep_id}/{run.id}",
                }
                temporary = directory / f"{run.id}.tmp"
                temporary.write_text(json.dumps(config, indent=2), encoding="utf-8")
                temporary.replace(directory / "best_config.json")
                best_loss = loss
                print(f"Saved best config for run {run.id}, validation loss {loss:.5f}", flush=True)

    wandb.agent(sweep_id, project=PROJECT, function=trial, count=args.count)


if __name__ == "__main__":
    main()
