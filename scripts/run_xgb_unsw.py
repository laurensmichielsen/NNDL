"""
The first run will answer two questions:
1) how well does XGBoost classify clean traffic?
2) how much does performance drop when the same validation rows have missing features?
"""

# The UNSW dataset contains an input column called attack_cat that defines the category
# of attack/network intrusion, thus also giving away the label. Drop it.

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss
from sklearn.model_selection import train_test_split

# Allow running this script directly from the repository root.
ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from data_preparation.corrupt import DataCorruptorMCAR
from models.XGB import build_xgb

DATA = ROOT / "data" / "unsw_nb15"
SEED = 101
NOISE_LEVELS = (0.1, 0.3, 0.5)
CATEGORICAL = [
    "proto",
    "service",
    "state",
]  # define the categorical variables to turn into indicator/"dummy" variables (one-hot encode them)


def encode_features(frame):
    return pd.get_dummies(frame, columns=CATEGORICAL, dtype="float32")


def report(name, model, features, labels):
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)
    print(
        f"{name}: "
        f"log_loss={log_loss(labels, probabilities, labels=model.classes_):.4f}, "
        f"balanced_accuracy={balanced_accuracy_score(labels, predictions):.4f}, "
        f"macro_f1={f1_score(labels, predictions, average='macro'):.4f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    train = pd.read_csv(DATA / "UNSW_NB15_training-set.csv")
    train, validation = train_test_split(
        train, test_size=0.125, stratify=train["label"], random_state=SEED,
    )
    split = "test" if args.test else "validation"
    evaluation = pd.read_csv(DATA / "UNSW_NB15_testing-set.csv") if args.test else validation

    columns_to_drop = ["id", "attack_cat", "label"]
    train_x = encode_features(train.drop(columns=columns_to_drop))
    eval_x = encode_features(evaluation.drop(columns=columns_to_drop))
    eval_x = eval_x.reindex(columns=train_x.columns, fill_value=0)
    y_train = train["label"]
    y_eval = evaluation["label"]

    model = build_xgb(num_classes=2, seed=SEED)
    model.fit(train_x, y_train)

    report(f"{split}, clean", model, eval_x, y_eval)

    # Mask all indicators for a categorical feature together.
    groups = [[col for col in eval_x if col.startswith(f"{name}_")] for name in CATEGORICAL]
    grouped_columns = {col for group in groups for col in group}
    groups.extend([col] for col in eval_x if col not in grouped_columns)
    corruptor = DataCorruptorMCAR(eval_x, SEED, groups, "label")
    for noise_level in NOISE_LEVELS:
        corrupted_x = corruptor.corrupt_data(noise_level, np.nan)
        report(f"{split}, {noise_level:.0%} missing", model, corrupted_x, y_eval)


if __name__ == "__main__":
    main()
