"""Run the configured tabular corruption experiments and save results as JSON."""

import argparse
import importlib.util
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.optim import Adam

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.MLP import MLP
from data_preparation.corrupt import DataCorruptorMCAR
from data_preparation.create_dataframe import CreateDataFrame
from data_preparation.normalize import DataNormalizer
from train import train_model
from test import test_model


def sample_rows(frame, count, seed):
    if count > len(frame):
        raise ValueError(f"Requested {count} rows, but only {len(frame)} are available")
    if count == len(frame):
        return frame.copy()
    return train_test_split(frame, train_size=count, stratify=frame["_target"], random_state=seed)[0]


def load_splits(dataset, sizes, seed):
    n_train, n_val, n_test = sizes
    if dataset == "covtype":
        creator = CreateDataFrame([str(ROOT / "data/covtype/covtype.csv")], [], [], False, "Cover_Type", 0.7, 0.1, 0.2, seed)
        frame = creator.df.copy()
        frame = frame.rename(columns={"Cover_Type": "_target"})
        frame["_target"] -= 1
    elif dataset == "miniboone":
        creator = CreateDataFrame([str(ROOT / "data/MiniBooNE/MiniBooNE_PID.csv")], ["task_split", "task_id", "task_name"], [], False, "label", 0.7, 0.1, 0.2, seed)
        frame = creator.df.copy()
        frame = frame.rename(columns={"label": "_target"})
    elif dataset == "cyber":
        train_creator = CreateDataFrame([str(ROOT / "data/cyber/UNSW_NB15_training-set.csv")], ["id", "attack_cat"], [], False, "label", 0.7, 0.1, 0.2, seed)
        test_creator = CreateDataFrame([str(ROOT / "data/cyber/UNSW_NB15_testing-set.csv")], ["id", "attack_cat"], [], False, "label", 0.7, 0.1, 0.2, seed)
        train = train_creator.df.rename(columns={"label": "_target"})
        test = test_creator.df.rename(columns={"label": "_target"})
        train = sample_rows(train, n_train + n_val, seed)
        train, val = train_test_split(train, test_size=n_val, stratify=train["_target"], random_state=seed)
        return [train.reset_index(drop=True), val.reset_index(drop=True), sample_rows(test, n_test, seed).reset_index(drop=True)]
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    frame = sample_rows(frame, n_train + n_val + n_test, seed)
    train_val, test = train_test_split(frame, test_size=n_test, stratify=frame["_target"], random_state=seed)
    train, val = train_test_split(train_val, test_size=n_val, stratify=train_val["_target"], random_state=seed)
    return [part.reset_index(drop=True) for part in (train, val, test)]


def prepare_frames(parts, dataset):
    features = [part.drop(columns="_target") for part in parts]
    labels = [part[["_target"]].copy() for part in parts]
    categorical = features[0].select_dtypes(exclude="number").columns.tolist()
    numeric = [col for col in features[0].columns if col not in categorical]
    if any(not np.isfinite(part[numeric].to_numpy(dtype=float)).all() for part in features):
        raise ValueError("Input contains missing or non-finite numeric values; clean them explicitly before the sweep")
    if dataset == "covtype":
        continuous = [c for c in numeric if not c.startswith(("Wilderness_Area", "Soil_Type"))]
    elif dataset == "cyber":
        continuous = [c for c in numeric if c != "is_sm_ips_ports"]
    else:
        continuous = numeric
    # Category vocabularies come from the training split. Unseen categories map to all zeros.
    encoded = [pd.get_dummies(part, columns=categorical, dtype=float) for part in features]
    encoded = [part.reindex(columns=encoded[0].columns, fill_value=0).astype(float) for part in encoded]
    return encoded, labels, continuous


def make_groups(columns, configured):
    groups = configured if configured is not None else [columns[i:i + 5] for i in range(0, len(columns), 5)]
    flat = [c for group in groups for c in group]
    if not groups or any(not group for group in groups) or len(flat) != len(set(flat)) or set(flat) != set(columns):
        raise ValueError("Groups must partition the continuous corruptible features exactly once")
    return groups


def corrupt_splits(parts, groups, mechanism, p, encoding, seed):
    if not 0 <= p <= 1:
        raise ValueError("Corruption severity must be between 0 and 1")
    if encoding not in ("nan", "zero"):
        raise ValueError(f"Unknown encoding: {encoding}")
    columns = [c for group in groups for c in group]
    if mechanism != "mcar":
        raise ValueError(f"Unsupported mechanism: {mechanism}")
    out = []
    for split_index, frame in enumerate(parts):
        result = frame.copy()
        split_seed = int(np.random.SeedSequence([seed, split_index]).generate_state(1)[0])
        corruptor = DataCorruptorMCAR(frame[columns], split_seed, groups, "_target")
        result.loc[:, columns] = corruptor.corrupt_data(p, np.nan if encoding == "nan" else 0.0)
        out.append(result)
    return out


def build_model(name, x_train, n_classes, params, seed, device):
    if name == "mlp":
        return MLP(params["num_hidden_layers"], x_train.shape[1], n_classes, params["hidden_layer_size"], params["dropout"]).to(device)
    if name == "ft_transformer":
        spec = importlib.util.spec_from_file_location("ft_transformer", ROOT / "models/FT-Transformer.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.FTTransformer(x_train.shape[1], n_classes, params["token_dim"], params["num_heads"], params["num_layers"], params["dropout"]).to(device)
    raise ValueError(f"Unknown model: {name}")


def run_model(name, parts, labels, columns, encoding, params, seed, output_path):
    train_labels = labels[0].iloc[:, 0].to_numpy()
    n_classes = len(np.unique(train_labels))
    if not np.array_equal(np.unique(train_labels), np.arange(n_classes)):
        raise ValueError("Training labels must be contiguous class indices starting at zero")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    normalizer = DataNormalizer(
        parts[0], labels[0], parts[1], labels[1], parts[2], labels[2],
        columns, params["batch_size"], add_missing_indicators=(encoding == "nan"),
    )
    loaders = normalizer.get_dataloaders(shuffle_test=False)
    model = build_model(name, normalizer.train_x, n_classes, params, seed, device)
    loss = nn.NLLLoss() if name == "mlp" else nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"])
    train_model(model, loaders[0], loaders[1], params["epochs"], optimizer, loss, device, params["patience"], params["min_delta"], str(output_path) + ".pt")
    result_path = Path(str(output_path) + ".json")
    test_model(model, loaders[2], loss, device, str(result_path), output_type="log_probs" if name == "mlp" else "logits")
    return json.loads(result_path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "scripts/noise_config.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    for key, allowed in {
        "datasets": {"covtype", "cyber", "miniboone"},
        "models": {"mlp", "ft_transformer"},
        "mechanisms": {"mcar"},
        "encodings": {"zero", "nan"},
        "regimes": {"dirty_train", "dirty_inference"},
    }.items():
        if not config[key] or not set(config[key]).issubset(allowed):
            raise ValueError(f"Invalid {key}: {config[key]}")
    output_dir = ROOT / config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    for dataset, seed in itertools.product(config["datasets"], config["seeds"]):
        parts = load_splits(dataset, config["sizes"][dataset], seed)
        clean, labels, continuous = prepare_frames(parts, dataset)
        groups = make_groups(continuous, config["groups"].get(dataset))
        conditions = itertools.product(config["mechanisms"], config["encodings"], config["regimes"], config["severities"])
        for mechanism, encoding, regime, p in conditions:
            corrupted = corrupt_splits(clean, groups, mechanism, p, encoding, seed)
            inputs = corrupted if regime == "dirty_train" else [clean[0], clean[1], corrupted[2]]
            for name in config["models"]:
                run_id = f"{dataset}_{name}_{mechanism}_{encoding}_{regime}_p{p}_seed{seed}"
                path = output_dir / run_id
                if Path(str(path) + ".json").exists() or Path(str(path) + ".pt").exists():
                    raise FileExistsError(f"Results already exist for {run_id}; choose a new output directory")
                print(f"Running {run_id}", flush=True)
                overrides = config.get("hyperparameter_overrides", {}).get(dataset, {}).get(name, {})
                params = {**config["hyperparameters"][name], **overrides}
                result = run_model(name, inputs, labels, continuous, encoding, params, seed, path)
                result["experiment"] = {"dataset": dataset, "model": name, "seed": seed, "severity": p, "mechanism": mechanism, "encoding": encoding, "regime": regime, "groups": groups, "sizes": config["sizes"][dataset], "hyperparameters": params}
                Path(str(path) + ".json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
