"""UNSW-NB15 grouped MCAR experiments using the report's Table 3 settings."""
import argparse
import importlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROJECT = "nndl-unsw-final"
MODELS = ("mlp", "ft", "xgb")
SEEDS = (101, 102, 103)
LEVELS = (.1, .3, .5)
METRICS = ["accuracy", "balanced_accuracy", "macro_f1", "loss", "normal_recall", "attack_recall"]


DEFAULTS = {
    "mlp": dict(num_hidden_layers=4, hidden_layer_size=256, dropout=.2,
                batch_size=256, learning_rate=.001, weight_decay=.0001),
    "ft": dict(token_dim=64, num_heads=4, num_layers=3, dropout=0.,
               batch_size=64, learning_rate=.0001, weight_decay=0.),
    "xgb": dict(n_estimators=600, max_depth=8, learning_rate=.2),
}


def prepare(seed, smoke, tuning=None):
    n, v, t = (256, 64, 128) if smoke else (50000, 10000, 20000)

    def sample(split, size):
        df = pd.read_csv(ROOT / f"data/unsw_nb15/UNSW_NB15_{split}-set.csv")
        if size is None:
            return df
        return train_test_split(df, train_size=size, stratify=df.label, random_state=seed)[0]

    # The Covertype MLP sweep reserves 12.5% of the non-test pool.
    if tuning == "mlp" and not smoke:
        pool = sample("training", None)
        v = .125
    else:
        pool = sample("training", n + v)
    train, val = train_test_split(pool, test_size=v, stratify=pool.label, random_state=seed)
    frames = [train, val]
    if not tuning:
        frames.append(sample("testing", t))
    labels = [df.label.to_numpy(dtype=np.int64, copy=True) for df in frames]
    cats = ["proto", "service", "state"]
    encoded = [pd.get_dummies(df.drop(columns=["id", "attack_cat", "label"]), columns=cats)
               for df in frames]
    # Match the feature branch's default cyber groups in original column order.
    cols = [c for c in train if c not in cats + ["id", "attack_cat", "label", "is_sm_ips_ports"]]
    order = cols + [c for c in encoded[0] if c not in cols]
    raw = [df.reindex(columns=order, fill_value=0).to_numpy(dtype=float) for df in encoded]
    if not all(np.isfinite(x).all() for x in raw):
        raise ValueError("Non-finite clean inputs")
    def standardize(arrays):
        k = len(cols)
        scaler = StandardScaler().fit(arrays[0][:, :k])
        for array in arrays:
            array[:, :k] = scaler.transform(array[:, :k])

    if tuning:
        if tuning != "xgb":
            # Match the row-major copies used by inputs() so scaling has the
            # same floating-point reduction order in tuning and evaluation.
            raw = [np.ascontiguousarray(a) for a in raw]
            standardize(raw)
        return [a.astype("float32") for a in raw], labels

    groups = [cols[i:i+5] for i in range(0, len(cols), 5)]
    print("Groups", groups, "Test counts", np.bincount(labels[2]), flush=True)
    draws = {}
    for i in (0, 2):
        stream = np.random.SeedSequence([seed, i]).generate_state(1)[0]
        draws[i] = np.random.RandomState(stream).uniform(size=(len(raw[i]), len(groups)))

    def inputs(model, pipeline, split, p):
        x = [a.copy() for a in raw]
        k = len(cols)
        mask = np.repeat(draws[split] < p, 5, axis=1)[:, :k]
        if pipeline == "A":
            x[split][:, :k][mask] = 0
        if pipeline == "B" or model != "xgb":
            standardize(x)
        if pipeline == "B":
            # Directly fill the selected positions, equivalent to NaN then fillna(-1).
            x[split][:, :k][mask] = -1
        return [a.astype("float32") for a in x]

    return inputs, labels


def network(name, width, params):
    if name == "mlp":
        from models.MLP import MLP
        return MLP(params["num_hidden_layers"], width, 2, params["hidden_layer_size"], params["dropout"])
    transformer = importlib.import_module("models.FT-Transformer").FTTransformer
    return transformer(width, 2, params["token_dim"], params["num_heads"],
                       params["num_layers"], params["dropout"])


def fit(name, seed, x, y, device, path, smoke, params, *, epochs=None, callback=None):
    if name == "xgb":
        from models.XGB import build_xgb
        if smoke:
            params = dict(params, n_estimators=3)
        model = build_xgb(2, seed=seed, **params).set_params(n_jobs=4)
        model.fit(x[0], y[0])
        model.save_model(str(path) + ".ubj")
        return model
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from scripts.train import train_model, validate

    torch.manual_seed(seed)
    model = network(name, x[0].shape[1], params).to(device)
    loss = torch.nn.NLLLoss() if name == "mlp" else torch.nn.CrossEntropyLoss()
    epochs = epochs or (100 if name == "mlp" else 50)
    loaders = [DataLoader(TensorDataset(torch.from_numpy(x[i]), torch.from_numpy(y[i])),
                          batch_size=params["batch_size"], shuffle=(i == 0)) for i in (0, 1)]
    optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"],
                                 weight_decay=params["weight_decay"])
    train_model(model, *loaders, 1 if smoke else epochs, optimizer, loss, device,
                patience=5, save_path=str(path) + ".pt", epoch_callback=callback)
    model.eval()
    if callback is not None:
        return validate(model, loaders[1], loss, device)
    return model


def score(name, model, x, y, device, result_path=None):
    if name == "xgb":
        probs = model.predict_proba(x)
        pred = probs.argmax(1)
        loss = log_loss(y, probs)
    else:
        with torch.no_grad():
            out = torch.cat([model(b.to(device)).cpu() for b in torch.from_numpy(x).split(64)])
        logp = out if name == "mlp" else out.log_softmax(1)
        probs = logp.exp().numpy()
        loss = torch.nn.functional.nll_loss(logp, torch.from_numpy(y)).item()
        pred = out.argmax(1).numpy()
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    normal, attack = tn / (tn + fp), tp / (tp + fn)
    metrics = dict(accuracy=(pred == y).mean(), balanced_accuracy=(normal + attack) / 2,
                   macro_f1=f1_score(y, pred, average="macro"), loss=loss,
                   normal_recall=normal, attack_recall=attack, tn=tn, fp=fp, fn=fn, tp=tp)
    if result_path is not None:
        details = {
            "accuracy": metrics["accuracy"], "balanced_accuracy": metrics["balanced_accuracy"],
            "macro_f1": metrics["macro_f1"], "test_loss": loss,
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
            "classification_report": classification_report(y, pred, output_dict=True, zero_division=0),
            "roc_auc": float(roc_auc_score(y, probs[:, 1])),
        }
        temporary = result_path.with_suffix(".tmp")
        with temporary.open("w") as stream:
            json.dump(dict(metrics=details, labels=y.tolist(), predictions=pred.tolist(),
                           probabilities=probs.tolist()), stream, allow_nan=False)
        temporary.replace(result_path)
    return metrics


def run(args, name, seed, inputs, y):
    folder = args.out / f"{name}_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    params = DEFAULTS[name]
    source = None
    if args.tuning:
        winner = json.loads((args.tuning / name / "best_config.json").read_text())
        if winner["model"] != name or winner["smoke"] != args.smoke:
            raise ValueError("Incompatible tuning configuration")
        params = winner["params"]
        # The MLP tuning pool has a different vocabulary. Its weights cannot
        # be transferred. FT and raw XGB use the exact seed-101 sweep split.
        if name in ("ft", "xgb") and seed == winner["seed"]:
            source = args.tuning / name / Path(winner["checkpoint"]).name
            if not source.is_file():
                raise FileNotFoundError(source)
    config = folder / "params.json"
    if config.exists() and json.loads(config.read_text()) != params:
        raise ValueError("Parameters changed. Choose a fresh --out directory.")
    if not config.exists() and any(folder.iterdir()) and args.tuning:
        raise ValueError("Existing experiment directory. Choose a fresh --out directory.")
    if not config.exists():
        config.write_text(json.dumps(params, indent=2))
    if source is not None:
        target = folder / ("A_clean" + source.suffix)
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise ValueError("Clean checkpoint differs from the tuning winner. Choose a fresh --out.")
        if not target.exists():
            temporary = target.with_suffix(".tmp")
            shutil.copyfile(source, temporary)
            temporary.replace(target)
    results = folder / "scores.csv"
    rows = pd.read_csv(results).to_dict("records") if results.exists() else []
    done = {(r["pipeline"], r["regime"], r["p"]) for r in rows}
    clean = {}
    for pipeline in "AB":
        for regime, levels in [("clean", [0.]), ("inference", LEVELS), ("training", LEVELS)]:
            for p in levels:
                key = pipeline, regime, p
                if key in done:
                    continue
                print(name, seed, *key, flush=True)
                training = regime == "training"
                x = inputs(name, pipeline, 0 if training else 2, p)
                # Neural clean preprocessing is identical. XGB thresholds use different units.
                base = pipeline if name == "xgb" else "A"
                tag = f"{pipeline}_train_{p}" if training else f"{base}_clean"
                path = folder / tag
                if training:
                    model = fit(name, seed, x, y, args.device, path, args.smoke, params)
                else:
                    if base not in clean:
                        if name == "xgb" and Path(str(path) + ".ubj").exists():
                            clean[base] = build_xgb(2)
                            clean[base].load_model(str(path) + ".ubj")
                        elif name != "xgb" and Path(str(path) + ".pt").exists():
                            w = x[0].shape[1]
                            net = network(name, w, params)
                            net.load_state_dict(torch.load(str(path) + ".pt", map_location="cpu", weights_only=True))
                            clean[base] = net.to(args.device).eval()
                        else:
                            clean[base] = fit(name, seed, x, y, args.device, path, args.smoke, params)
                    model = clean[base]
                result_path = folder / f"{pipeline}_{regime}_{p}.json" if args.tuning else None
                metrics = score(name, model, x[2], y[2], args.device, result_path)
                print(metrics, flush=True)
                rows.append(dict(model=name, seed=seed, pipeline=pipeline, regime=regime, p=p, **metrics))
                tmp = folder / "scores.tmp"
                pd.DataFrame(rows).to_csv(tmp, index=False)
                tmp.replace(results)


def summarize(out):
    df = pd.concat([pd.read_csv(out / f"{m}_{s}/scores.csv") for m in MODELS for s in SEEDS])
    keys = ["model", "pipeline", "regime", "p", "seed"]
    if len(df) != 126 or df.duplicated(keys).any() or df[METRICS].isna().any().any():
        raise ValueError("Incomplete sweep")
    df.to_csv(out / "all.csv", index=False)
    def report(data, by, file):
        groups = data.groupby(by)[METRICS]
        mean = groups.mean()
        half = 4.302653 * groups.std() / np.sqrt(3)
        pd.concat([mean, (mean-half).add_suffix("_lo"), (mean+half).add_suffix("_hi")],
                  axis=1).to_csv(out / file)
    report(df, keys[:-1], "means.csv")
    for col, a, b, file in [("pipeline", "B", "A", "B_minus_A.csv"),
                            ("regime", "training", "inference", "timing.csv")]:
        by = [k for k in keys if k != col]
        data = df[df.regime != "clean"].set_index(by)
        delta = data[data[col] == a][METRICS] - data[data[col] == b][METRICS]
        report(delta.reset_index(), by[:-1], file)


def log_results(args, seed=None):
    import wandb

    if seed is None:
        folder = args.out
        name = "summary"
        tables = ["all", "means", "B_minus_A", "timing"]
        config = {"seeds": list(SEEDS)}
    else:
        folder = args.out / f"{args.model}_{seed}"
        name = f"{args.model}-eval-{seed}"
        tables = ["scores"]
        config = dict(model=args.model, seed=seed, **json.loads((folder / "params.json").read_text()))
    marker = folder / "wandb_run.txt"
    if marker.exists():
        return
    with wandb.init(project=PROJECT, name=name, group=args.model or "summary", config=config,
                    dir=str(folder.resolve()), job_type="evaluation" if seed else "summary",
                    mode="offline" if args.smoke else "online") as run:
        for table in tables:
            frame = pd.read_csv(folder / f"{table}.csv")
            run.log({table: wandb.Table(dataframe=frame)})
            if seed:
                for row in frame.itertuples():
                    label = f"{row.pipeline}/{row.regime}/{row.p}"
                    for metric in METRICS:
                        run.summary[f"{label}/{metric}"] = getattr(row, metric)
    marker.write_text(run.id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tuning", type=Path, help="Directory containing model winners")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.out is None:
        args.out = args.tuning / "experiments" if args.tuning else Path("results/unsw")
    if args.smoke:
        args.out = args.out / "smoke"
        if args.tuning:
            args.tuning = args.tuning / "smoke"
    if args.summary:
        summarize(args.out)
        if args.wandb:
            log_results(args)
    else:
        # Keep the two macOS OpenMP runtimes in separate processes.
        if not args.model:
            parser.error("Choose --model mlp, ft or xgb")
        if args.model == "xgb":
            from models.XGB import build_xgb
        else:
            import torch
        if args.model != "xgb" and args.device == "mps" and not torch.backends.mps.is_available():
            parser.error("MPS unavailable. Use --device cpu.")
        for seed in args.seeds:
            inputs, labels = prepare(seed, args.smoke)
            run(args, args.model, seed, inputs, labels)
            if args.wandb:
                log_results(args, seed)
