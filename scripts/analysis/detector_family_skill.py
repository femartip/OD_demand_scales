import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.experiment import (FAMILY_DISPLAY_NAMES, MODEL_FAMILIES, PARTITIONS, PROMPT_STRATEGIES,
                               annotator_figure_dir, figures_dir, results_dir)

plt.rcParams.update({"font.size": 13, "axes.labelsize": 15, "legend.fontsize": 12, "pdf.fonttype": 42, "ps.fonttype": 42})
# Label, colour, marker and vertical offset within each family row.
baselines = {
    "dinov2": ("DINOv2", "#2964a2", "s", 0),
    "resnet50": ("ResNet-50", "#008477", "^", 0.28),
    "ionescu": ("Ionescu", "#823e91", "D", 0),
    "ic9600": ("IC9600", "#ac5e0a", "v", -0.28),
    "mllm_count": ("Count", "#5f6b6d", "P", 0),
    "mllm_direct": ("Direct", "#b8860b", "X", 0.28),
}


def pooled_skill(frame):
    # Pool squared errors across detector-image pairs before computing skill.
    totals = frame.groupby("version")[["error", "baseline_error"]].sum()
    return 1 - totals["error"] / totals["baseline_error"]


parser = argparse.ArgumentParser(description="Compare rubric and baseline MSE skill by detector family.")
parser.add_argument("version")
parser.add_argument("baselines", nargs="+", choices=baselines)
parser.add_argument("prompt_strategy", choices=PROMPT_STRATEGIES)
parser.add_argument("--partition", required=True, choices=PARTITIONS)
parser.add_argument("--annotator", help="Annotator selected in the evaluator run")
parser.add_argument("--predictor", choices=("isotonic", "ridge", "rf", "gb"), default="gb")
args = parser.parse_args()

suffix = "" if args.prompt_strategy == "zeroshot" else f"_{args.prompt_strategy}"
run_name = args.predictor + suffix + ("_cv" if args.partition == "locked_confirmation" else "")
run_dir = annotator_figure_dir(results_dir(args.version, args.partition, args.prompt_strategy) / "predictive_power" / run_name, args.annotator)
results = pd.read_csv(run_dir / "per_model.csv")
results["error"] = results["n_images"] * results["rmse"] ** 2
results["baseline_error"] = results["n_images"] * results["baseline_rmse"] ** 2
figure_dir = figures_dir(args.version, args.partition, args.annotator)
figure_dir.mkdir(parents=True, exist_ok=True)

rubric = f"{args.version}:levels"
styles = {rubric: ("Rubric", "#FF6859", "o", -0.28), **{name: baselines[name] for name in args.baselines}}
blocks = {"All YOLO": [family for family in MODEL_FAMILIES if family.startswith("yolo")],
          "All DETR-based": ["detr", "rtdetr", "rtdetr-v2", "rfdetr", "dfine"]}
labels = {**FAMILY_DISPLAY_NAMES, "rtdetr-v2": "RT-DETR v2"}
groups = {"All detectors": [model for models in MODEL_FAMILIES.values() for model in models]}
for name, families in blocks.items():
    groups[name] = [model for family in families for model in MODEL_FAMILIES[family]]
    groups.update({labels[family]: MODEL_FAMILIES[family] for family in families})
groups.update({labels[family]: MODEL_FAMILIES[family] for family in ("faster-rcnn", "retinanet")})

for cohort, frame in results.groupby("cohort"):
    frame = frame.set_index("model")
    scores = pd.DataFrame({name: pooled_skill(frame.loc[models]) for name, models in groups.items()}).T[list(styles)]
    fig, ax = plt.subplots(figsize=(5.65, 6.95), layout="constrained")
    y = np.arange(len(scores))
    for method, (label, color, marker, shift) in styles.items():
        ax.plot(scores[method], y + shift, linestyle="none", marker=marker, color=color, label=label,
                markersize=7.5 if method == rubric else 6.5, markeredgecolor="white", markeredgewidth=0.7)
    ax.set_yticks(y, scores.index)
    ax.set(ylim=(len(y) - 0.55, -0.55), xlabel="MSE skill")
    ax.set_xlim(min(0.075, scores.min().min() - 0.01), max(0.32, scores.max().max() + 0.01))
    ax.grid(axis="x", alpha=0.15)
    ax.set_axisbelow(True)
    for name in (*blocks, "Faster R-CNN"):
        ax.axhline(scores.index.get_loc(name) - 0.5, linewidth=0.8, color="grey", alpha=0.4)
    fig.legend(loc="outside upper center", ncol=min(4, len(styles)), frameon=False, handlelength=1, handletextpad=0.3, columnspacing=0.9)

    stem = figure_dir / (f"detector_family_skill_{args.predictor}{suffix}" + ("" if cohort == "random" else f"_{cohort}"))
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png", dpi=210)
    plt.close(fig)
    print(f"Saved detector family skill to {stem}.pdf and {stem}.png")
