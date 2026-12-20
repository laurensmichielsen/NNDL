"""Rebuild the paper figures and pointwise intervals from the Covertype JSON files."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "paper" / "figures"
MODELS = {
    "mlp": ("MLP", "#0072B2", "o"),
    "ft_transformer": ("FT-Transformer", "#D55E00", "^"),
    "xgboost": ("XGBoost", "#008363", "s"),
}
SEEDS = (101, 102, 103)
LEVELS = np.array([0, 10, 30, 50])
REGIMES = ("dirty_train", "dirty_inference")
ENCODINGS = ("zero", "nan_sentinel")
METRICS = ("accuracy", "macro_f1", "balanced_accuracy", "test_loss")


def result_path(model, encoding, regime, level, seed):
    name = f"covtype_{model}_mcar_{encoding}_{regime}_p{level/100:.1f}_seed{seed}.json"
    if encoding == "nan_sentinel":
        return RESULTS / "covtype_nan_sentinel" / name
    if model == "xgboost":
        path, = (RESULTS / "xgb_covtype_zero_train_or_test").rglob(name)
        return path
    if model == "ft_transformer":
        return RESULTS / "ft_covtype_zero_train_or_test" / name
    # Only these three seed-101 files use the original MLP directory.
    original = seed == 101 and regime == "dirty_inference" and level < 50
    return RESULTS / ("noise_sweep" if original else "noise_sweep_zero_train_or_test") / name


def load_scores():
    config = json.loads((ROOT / "scripts/noise_config_nan_covtype.json").read_bytes())
    scores = {}
    labels = {}
    baseline = {}
    for model in MODELS:
        for encoding in ENCODINGS:
            for regime in REGIMES:
                values = np.empty((len(LEVELS), len(SEEDS), len(METRICS)))
                for i, level in enumerate(LEVELS):
                    for j, seed in enumerate(SEEDS):
                        if level == 0 and regime == "dirty_inference":
                            values[i, j] = scores[model, encoding, "dirty_train"][0, j]
                            continue
                        recorded = regime if level else "dirty_inference"
                        path = result_path(model, encoding, recorded, level, seed)
                        run = json.loads(path.read_bytes())
                        expected = dict(dataset="covtype", mechanism="mcar", model=model,
                                        encoding=encoding, regime=recorded, severity=level/100,
                                        seed=seed, sizes=config["sizes"]["covtype"],
                                        groups=config["groups"]["covtype"],
                                        hyperparameters=config["hyperparameters"][model])
                        if encoding == "nan_sentinel":
                            expected["imputation_value"] = -1
                        for key, value in expected.items():
                            if run["experiment"][key] != value:
                                raise ValueError(f"{path}: unexpected {key}")
                        y = np.asarray(run["labels"])
                        pred = np.asarray(run["predictions"])
                        prob = np.asarray(run["probabilities"])
                        if (y.shape != (20000,) or prob.shape != (20000, 7)
                                or not np.array_equal(labels.setdefault(seed, y), y)
                                or not np.array_equal(pred, prob.argmax(axis=1))
                                or (prob < 0).any() or not np.allclose(prob.sum(axis=1), 1)):
                            raise ValueError(f"{path}: inconsistent predictions or split")
                        cm = np.bincount(7*y + pred, minlength=49).reshape(7, 7)
                        recall = cm.diagonal() / cm.sum(axis=1)
                        f1 = 2*cm.diagonal() / (cm.sum(axis=0) + cm.sum(axis=1))
                        values[i, j] = [run["metrics"][k] for k in METRICS]
                        np.testing.assert_allclose(values[i, j, :3],
                                                   [(pred == y).mean(), f1.mean(), recall.mean()],
                                                   err_msg=str(path))
                        if level == 0:
                            np.testing.assert_array_equal(baseline.setdefault((model, seed), pred),
                                                          pred, err_msg=str(path))
                scores[model, encoding, regime] = values
    return scores


def mean_ci(samples):
    # Each row holds three seed scores or three within-seed differences.
    n = samples.shape[1]
    return samples.mean(axis=1), t.ppf(.975, n-1) * samples.std(axis=1, ddof=1) / np.sqrt(n)


def summary(scores):
    with (OUT / "scores.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "regime", "p", "pipeline", "metric", *SEEDS,
                         "mean", "lower95", "upper95"])
        for model in MODELS:
            for regime in REGIMES:
                a, b = (scores[model, enc, regime] for enc in ENCODINGS)
                for pipeline, data in zip((*ENCODINGS, "nan_sentinel-minus-zero"), (a, b, b-a)):
                    for k, metric in enumerate(METRICS):
                        means, margins = mean_ci(data[:, :, k])
                        for i, level in enumerate(LEVELS):
                            if not level and (regime != REGIMES[0] or pipeline != "zero"):
                                continue
                            head = [model, regime, level/100, pipeline, metric] if level else [
                                model, "clean", 0, "clean", metric]
                            nums = [*data[i, :, k], means[i], means[i]-margins[i], means[i]+margins[i]]
                            writer.writerow([*head, *(f"{v:.9f}" for v in nums)])


def panels(rows):
    fig, axes = plt.subplots(rows, 2, figsize=(5.5, 1.63*rows + .77),
                             sharex=True, sharey="row", squeeze=False)
    height = fig.get_figheight()
    fig.subplots_adjust(left=.118, right=.986, bottom=.44/height, top=1-.51/height,
                        wspace=.105, hspace=.32)
    handles = [Line2D([], [], color=color, marker=marker, lw=1.3, ms=4, label=label)
               for label, color, marker in MODELS.values()]
    fig.legend(handles=handles, loc="upper center", frameon=False, ncol=3,
               handlelength=1.6, columnspacing=2.4, borderaxespad=.1)
    fig.text(.55, .025/height, "Group corruption probability (%)", ha="center", va="bottom")
    for ax in axes.flat:
        ax.set_xticks(LEVELS, [str(x) for x in LEVELS])
        ax.set_xlim(-4, 54)
        ax.grid(axis="y", color="#DDE2E5", lw=.55)
        ax.set_axisbelow(True)
        ax.tick_params(length=2.5, width=.6)
    return fig, axes


def curves(ax, series, style):
    for shift, (model, (_, color, marker)) in zip((-1.4, 0, 1.4), MODELS.items()):
        mean, half = mean_ci(series[model])
        # Small horizontal offsets keep the three intervals legible at each p.
        ax.errorbar(LEVELS + shift, mean, yerr=half, color=color, marker=marker,
                    linestyle=style, lw=1.15, ms=3.7, elinewidth=.8, capsize=1.65,
                    capthick=.8, markeredgewidth=.65, markerfacecolor="white" if style == "--" else color)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=600)
    plt.close(fig)


def overview():
    """One missing group, two replacements, same clean neural checkpoint."""
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(5.5, 2.05))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 396), ylim=(0, 148))
    ax.axis("off")
    ink, muted = "#192731", "#4D6370"

    def label(x, y, value, color=ink, bold=False):
        ax.text(x, y, value, ha="center", va="center", fontsize=8.5, color=color,
                weight="bold" if bold else "normal")

    def arrow(x, y, end_x, end_y):
        ax.annotate("", (end_x, end_y), (x, y),
                    arrowprops=dict(arrowstyle="-|>", color=muted, lw=.9))

    for i, (name, value) in enumerate([("Terrain", "3 missing"), ("Hillshade", "3 observed"),
                                       ("Distances", "4 observed"), ("Indicators", "44 observed")]):
        x = 99*i
        ax.add_patch(Rectangle((x+1, 116), 96, 31, facecolor="#FAE5D6" if not i else "#E8EFF2"))
        label(x+49, 138, name, bold=True)
        label(x+49, 125, value, "#963D0C" if not i else muted)
    ax.plot([49, 49, 346], [116, 105, 105], color=muted, lw=.8)
    label(198, 105, "  Missing elevation, aspect and slope  ", muted)
    ax.texts[-1].set_bbox(dict(facecolor="white", edgecolor="none", pad=0))
    for x, title, detail, result, color, bg in [
            (99, "A    Raw zero", "Fill with 0, then standardize", "Elevation input ≈ −10.6",
             "#953C00", "#FFF1E8"),
            (297, "B    Standardized −1", "Standardize, then fill with −1", "Elevation input = −1",
             "#00598B", "#E7F4FB")]:
        arrow(x, 105, x, 91)
        ax.add_patch(Rectangle((x-96, 46), 192, 44, facecolor=bg))
        label(x, 81, title, color, True)
        label(x, 68, detail)
        label(x, 55, result, color, True)
        arrow(x, 46, x, 32)
    ax.add_patch(Rectangle((3, 1), 390, 30, facecolor="#E8EFF2"))
    label(198, 22, "Same clean-trained neural model and same test record", bold=True)
    label(198, 9, "Compare the predicted class and the probability of the true class", muted)
    save(fig, "overview")


def by_pipeline(scores, secondary=False):
    fig, axes = panels(2)
    for i, row in enumerate(axes):
        for j, (ax, enc) in enumerate(zip(row, ENCODINGS)):
            label = "ABCD"[2*i+j]
            title = ("Raw zero", "Standardized −1")[j]
            ax.set_title(f"{label}   {title}", loc="left", pad=4)
            regime = "dirty_inference" if secondary else REGIMES[i]
            k = (1, 3)[i] if secondary else 0
            scale = 1 if secondary else 100
            series = {m: scale*scores[m, enc, regime][:, :, k] for m in MODELS}
            curves(ax, series, ("-", "--")[j])
        if secondary:
            if i == 0:
                row[0].set(ylim=(.1, .9), yticks=[.2, .4, .6, .8], ylabel="Macro F1")
            else:
                row[0].set_yscale("log")
                row[0].set(ylim=(.18, 42), ylabel="Cross-entropy")
                row[0].set_yticks([.25, 1, 4, 16], ["0.25", "1", "4", "16"])
                row[0].minorticks_off()
        else:
            timing = ("Training", "Inference")[i]
            row[0].set(ylim=(12, 96), yticks=[20, 40, 60, 80],
                       ylabel=f"{timing} only\nAccuracy (%)")
    save(fig, "metrics" if secondary else "accuracy")


def paired_effect(scores):
    fig, axes = panels(1)
    for ax, regime, title in zip(axes[0], REGIMES, ("A   Training only", "B   Inference only")):
        ax.set_title(title, loc="left", pad=4)
        ax.axhline(0, color="#66727B", lw=.75)
        ax.set(ylim=(-6, 44), yticks=[0, 10, 20, 30, 40])
        series = {m: 100*(scores[m, "nan_sentinel", regime][:, :, 0]
                          - scores[m, "zero", regime][:, :, 0]) for m in MODELS}
        curves(ax, series, "-")
    axes[0, 0].set_ylabel("Accuracy gain (pp)")
    save(fig, "paired_gain")


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold",
                         "axes.spines.right": False, "axes.spines.top": False,
                         "axes.edgecolor": "#6B757C", "axes.linewidth": .6,
                         "text.color": "#192731", "pdf.fonttype": 42})
    scores = load_scores()
    OUT.mkdir(parents=True, exist_ok=True)
    summary(scores)
    overview()
    by_pipeline(scores)
    paired_effect(scores)
    by_pipeline(scores, secondary=True)
