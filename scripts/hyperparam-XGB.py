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
    parser.add_argument("--count", type=int, default=10, help="Target number of finished W&B trials")
    parser.add_argument("--resume", metavar="ENTITY/PROJECT/SWEEP_ID", help="Continue an existing sweep")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")

    directory = ROOT / "results/xgb_tuning"
    remaining = args.count
    best_loss = float("inf")
    if args.resume:
        path = args.resume.split("/")
        if len(path) != 3 or path[1] != PROJECT or not all(path):
            parser.error(f"--resume requires ENTITY/{PROJECT}/SWEEP_ID")
        entity, _, sweep_id = path
        existing = wandb.Api().sweep(args.resume)
        runs = list(existing.runs)
        finished = [r for r in runs if r.state == "finished" and "validation_loss" in r.summary]
        remaining -= len(finished)
        if remaining <= 0:
            print(f"Sweep already has {len(finished)} completed trials.")
            return
        if existing.state.upper() != "RUNNING" or any(r.state in ("running", "pending") for r in runs):
            parser.error("Resume requires a running sweep with no trial currently in progress.")
        if finished:
            winner = min(finished, key=lambda r: r.summary["validation_loss"])
            config = json.loads((directory / "best_config.json").read_text(encoding="utf-8"))
            checkpoint = ROOT / config["clean_checkpoints"]["covtype"][str(SEED)]["xgboost"]["zero"]
            if config["output_dir"].split("/")[-2:] != [sweep_id, winner.id] or not checkpoint.is_file():
                parser.error("The local best config and checkpoint must match the saved sweep winner.")
            best_loss = winner.summary["validation_loss"]
        print(f"Resuming {sweep_id}: {len(finished)} finished, {remaining} remaining.", flush=True)
    else:
        entity = None
        sweep_id = wandb.sweep(SWEEP, project=PROJECT)

    reference = json.loads((ROOT / "scripts/noise_config.json").read_text(encoding="utf-8"))
    sizes = reference["sizes"]["covtype"]
    splits = load_splits("covtype", sizes, SEED)
    features, labels, _ = prepare_frames(splits[:2], "covtype")
    train_y, val_y = (frame.iloc[:, 0] for frame in labels)
    directory.mkdir(parents=True, exist_ok=True)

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

    wandb.agent(sweep_id, entity=entity, project=PROJECT, function=trial, count=remaining)


if __name__ == "__main__":
    main()
