"""Plot the three-seed Covertype MLP zero-encoding experiment."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from scipy.stats import t


RESULTS = Path(__file__).resolve().parents[1] / "results"
OUTPUT = RESULTS / "mlp_covtype_figures"
SEEDS = [101, 102, 103]
LEVELS = [0, 10, 30, 50]
METRICS = ["accuracy", "macro_f1"]
REGIMES = ["dirty_train", "dirty_inference"]
COLORS = ["#126B74", "#B34E21"]


def load_scores():
    # Axes: regime, severity, seed, metric. Use one shared baseline per seed.
    scores = np.empty((2, 4, 3, 2))
    for s, seed in enumerate(SEEDS):
        for i, level in enumerate(LEVELS):
            for r, regime in enumerate(REGIMES):
                if level == 0 and r == 1:
                    scores[r, i, s] = scores[0, i, s]
                    continue
                recorded_regime = "dirty_inference" if level == 0 else regime
                folder = "noise_sweep_zero_train_or_test"
                if seed == 101 and recorded_regime == "dirty_inference" and level < 50:
                    folder = "noise_sweep"
                name = f"covtype_mlp_mcar_zero_{recorded_regime}_p{level/100:.1f}_seed{seed}.json"
                run = json.loads((RESULTS / folder / name).read_bytes())
                if level == 0:
                    baseline_labels = run["labels"]
                if len(run["predictions"]) != 20000 or run["labels"] != baseline_labels:
                    raise ValueError(f"Inconsistent test split in {name}")
                scores[r, i, s] = [run["metrics"][key] for key in METRICS]
    return scores


def mean_ci(values):
    n = values.shape[1]
    return values.mean(axis=1), t.ppf(0.975, n - 1) * values.std(axis=1, ddof=1) / np.sqrt(n)


def figure(title, caption):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.76, bottom=0.23, wspace=0.30)
    fig.suptitle(title, x=0.09, y=0.98, ha="left", fontsize=16, fontweight="bold")
    fig.text(0.09, 0.045, caption, fontsize=9, color="#46535A")
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Group drop probability")
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    return fig, axes


def main():
    scores = load_scores()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig, axes = figure("Covertype MLP performance under grouped MCAR",
                       "Means and pointwise 95% t intervals across three seeds. Both curves share the clean baseline.")
    for m, ax in enumerate(axes):
        for r, label in enumerate(["Training-only corruption", "Test-only corruption"]):
            mean, half = mean_ci(scores[r, :, :, m])
            ax.errorbar(LEVELS, mean, yerr=half, color=COLORS[r], marker=["o", "s"][r],
                        linestyle=["-", "--"][r], capsize=4, label=label)
        ax.set_xticks(LEVELS)
        ax.set_ylim(0, 1)
        ax.set_ylabel(["Test accuracy", "Macro F1"][m])
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.08, 0.90),
               frameon=False, ncol=2)
    fig.savefig(OUTPUT / "performance.png", dpi=200)
    plt.close(fig)

    fig, axes = figure("Training-only minus test-only performance",
                       "Dots show individual seed differences. Squares and whiskers show the mean and paired 95% t interval.")
    x = np.array(LEVELS[1:])
    for m, ax in enumerate(axes):
        gaps = scores[0, 1:, :, m] - scores[1, 1:, :, m]
        if m == 0:
            gaps *= 100
        mean, half = mean_ci(gaps)
        ax.axhline(0, color="#707A80", lw=1, linestyle="--")
        for s in range(len(SEEDS)):
            ax.scatter(x - 1.6 + 0.5*s, gaps[:, s], color="#75929C", s=20, zorder=3)
        ax.errorbar(x + 1, mean, yerr=half, fmt="s", color="#263F54", capsize=5, zorder=4)
        ax.set_xticks(x)
        ax.set_xlim(4, 56)
        ax.set_ylabel(["Accuracy gap (percentage points)", "Macro F1 gap"][m])
        for level, avg, margin in zip(x, mean, half):
            print(f"{METRICS[m]} at {level}%: {avg:.4f} [{avg-margin:.4f}, {avg+margin:.4f}]")
    fig.savefig(OUTPUT / "paired_gap.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
