"""Replay the p=.5 MLP test masks, switching elevation and other fills separately."""
import json

import numpy as np
from scipy.stats import t
import torch

from noise_sweep import ROOT, build_model, corrupt_splits, load_splits, prepare_frames
from data_preparation.normalize import DataNormalizer


@torch.inference_mode()
def evaluate(config, seed):
    splits = load_splits("covtype", config["sizes"]["covtype"], seed)
    clean, labels, cols = prepare_frames(splits, "covtype")
    params = config["hyperparameters"]["mlp"]
    scaler = DataNormalizer(clean[0], labels[0], clean[1], labels[1], clean[2], labels[2],
                            cols, params["batch_size"])
    masked = corrupt_splits([scaler.train_x, scaler.val_x, scaler.test_x],
                            config["groups"]["covtype"], "mcar", .5, "nan", seed, "dirty_inference")[2]
    raw_zero = -clean[0][cols].mean() / clean[0][cols].std(ddof=0)
    model = build_model("mlp", clean[0], 7, params, seed, "cpu")
    path = ROOT / config["clean_checkpoints"]["covtype"][str(seed)]["mlp"]["nan_sentinel"]
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    target = torch.tensor(labels[2].values.ravel(), dtype=torch.long)
    scores = []
    for elevation, others in [(False, False), (True, False), (False, True), (True, True)]:
        fill = raw_zero.copy()
        if others:
            fill.loc[cols] = -1.
        fill["Elevation"] = -1. if elevation else raw_zero["Elevation"]
        x = torch.tensor(masked.fillna(fill).values, dtype=torch.float32)
        logp = model(x)
        pred = logp.argmax(1)
        loss = torch.nn.functional.nll_loss(logp, target).item()
        if elevation == others:
            folder = config["output_dir"] if others else "results/noise_sweep_zero_train_or_test"
            encoding = "nan_sentinel" if others else "zero"
            name = f"covtype_mlp_mcar_{encoding}_dirty_inference_p0.5_seed{seed}.json"
            saved = json.loads((ROOT / folder / name).read_bytes())
            np.testing.assert_array_equal(target.numpy(), saved["labels"])
            np.testing.assert_array_equal(pred.numpy(), saved["predictions"])
            np.testing.assert_allclose(loss, saved["metrics"]["test_loss"], rtol=1e-5)
        scores.append([100 * (pred == target).double().mean().item(), loss])
    print(f"Seed {seed}, raw zero for elevation = {raw_zero['Elevation']:.3f}", scores)
    return np.array(scores)


if __name__ == "__main__":
    config = json.loads((ROOT / "scripts/noise_config_nan_covtype.json").read_bytes())
    torch.set_num_threads(2)
    runs = np.stack([evaluate(config, s) for s in config["seeds"]])
    print("Accuracy (%) and NLL for raw zero, elevation only, others only, all:")
    print(runs.mean(axis=0))
    for i, j in [(1, 0), (2, 0), (3, 0), (3, 2), (3, 1)]:
        diff = runs[:, i] - runs[:, j]
        half = t.ppf(.975, len(diff)-1) * diff.std(axis=0, ddof=1) / np.sqrt(len(diff))
        print(f"Row {i+1} minus row {j+1}:", diff.mean(0), "+/-", half)
