"""Run the Covertype MCAR sweep with standardization before masking and imputation."""

import argparse
import itertools
import json
from pathlib import Path

from noise_sweep import ROOT, corrupt_splits, load_splits, make_groups, prepare_frames, run_model
from data_preparation.normalize import DataNormalizer


ENCODING = "nan_sentinel"
IMPUTATION_VALUE = -1.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "scripts/noise_config_nan_covtype.json")
    parser.add_argument("--seeds", type=int, nargs="+", help="Run only these configured seeds")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config["encodings"] != [ENCODING]:
        parser.error(f"The NaN sweep requires the {ENCODING} encoding.")
    seeds = config["seeds"] if args.seeds is None else list(dict.fromkeys(args.seeds))
    if not set(seeds).issubset(config["seeds"]):
        parser.error("--seeds must be selected from the configured seeds.")

    output_dir = ROOT / config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    for dataset, seed in itertools.product(config["datasets"], seeds):
        sizes = config["sizes"][dataset]
        clean, labels, continuous = prepare_frames(load_splits(dataset, sizes, seed), dataset)
        groups = make_groups(continuous, config["groups"].get(dataset))
        normalizer = DataNormalizer(
            clean[0], labels[0], clean[1], labels[1], clean[2], labels[2],
            continuous, batch_size=1,
        )
        standardized = [normalizer.train_x, normalizer.val_x, normalizer.test_x]
        configured = config.get("clean_checkpoints", {}).get(dataset, {}).get(str(seed), {})
        clean_checkpoints = {
            model: ROOT / encodings[ENCODING]
            for model, encodings in configured.items()
        }

        conditions = itertools.product(config["mechanisms"], config["regimes"], config["severities"])
        for mechanism, regime, severity in conditions:
            masked = corrupt_splits(standardized, groups, mechanism, severity, "nan", seed, regime)
            inputs = [part.fillna(IMPUTATION_VALUE) for part in masked]
            for model in config["models"]:
                run_id = f"{dataset}_{model}_{mechanism}_{ENCODING}_{regime}_p{severity}_seed{seed}"
                path = output_dir / run_id
                extension = ".ubj" if model == "xgboost" else ".pt"
                checkpoint = Path(f"{path}{extension}")
                result_path = Path(f"{path}.json")
                if result_path.exists() or checkpoint.exists():
                    raise FileExistsError(f"Results already exist for {run_id}; choose a new output directory")
                print(f"Running {run_id}", flush=True)
                params = config["hyperparameters"][model]
                clean_training = severity == 0 or regime == "dirty_inference"
                source = clean_checkpoints.get(model) if clean_training else None
                # Inputs are already standardized and imputed, so skip both steps in run_model.
                result = run_model(model, inputs, labels, [], ENCODING, params, seed, path, source)
                experiment = {
                    "dataset": dataset, "model": model, "seed": seed,
                    "severity": severity, "mechanism": mechanism, "encoding": ENCODING,
                    "regime": regime, "groups": groups, "sizes": sizes, "hyperparameters": params,
                    "imputation_value": IMPUTATION_VALUE,
                }
                if clean_training and source is None:
                    clean_checkpoints[model] = checkpoint
                if source is not None:
                    experiment["source_checkpoint"] = source.name if source.parent == output_dir else str(source)
                result["experiment"] = experiment
                result_path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
