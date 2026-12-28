import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.assessor import interval
from common.experiment import (FAMILY_DISPLAY_NAMES, MODEL_FAMILIES, PARTITIONS, PROMPT_STRATEGIES, annotator_figure_dir, figures_dir, results_dir, split_config_for_version)

plt.rcParams.update({"font.size": 13, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 15})
color = "#FF6859"
baseline_colors = ["#2964a2", "#008477", "#823e91", "#ac5e0a", "#5f6b6d", "#b8860b"]
baseline_markers = ["s", "^", "D", "v", "P", "X"]
baseline_names = {"dinov2": "DINOv2", "resnet50": "ResNet-50", "ionescu": "Ionescu", "ic9600": "IC9600", "mllm_count": "Count", "mllm_direct": "Direct"}


def calibrate(frame, weights):
    predicted = frame.pivot(index=["dataset", "image_id"], columns="model", values="prediction")
    observed = frame.pivot(index=["dataset", "image_id"], columns="model", values="score").loc[predicted.index, predicted.columns]
    # Quantile bins of each detector's own predictions. Equal predictions always share a bin,
    # so a detector with few distinct predictions gets fewer bins.
    bins = predicted.apply(lambda column: pd.qcut(column, args.bins, labels=False, duplicates="drop"))
    detector_bins = pd.concat([pd.DataFrame({"bin": bins[model], "predicted": predicted[model], "observed": observed[model]})
                               .groupby("bin").agg(predicted=("predicted", "mean"), observed=("observed", "mean"), n_images=("observed", "size"))
                               .reset_index().assign(model=model) for model in predicted])

    # Panel-wide curve: bins of the same rank combined over detectors, weighted by their image counts.
    # Intervals resample images with all their detectors, keeping each detector's bins fixed.
    p, y, b = predicted.to_numpy(), observed.to_numpy(), bins.to_numpy()
    ranks = np.arange(b.max() + 1)
    masks = b[:, :, None] == ranks
    pairs, predicted_sums, observed_sums = masks.sum(axis=1), (p[:, :, None] * masks).sum(axis=1), (y[:, :, None] * masks).sum(axis=1)
    boot_pairs = weights @ pairs
    boot = np.divide(weights @ observed_sums, boot_pairs, out=np.full(boot_pairs.shape, np.nan), where=boot_pairs > 0)
    overall = pd.DataFrame({"bin": ranks, "predicted": predicted_sums.sum(axis=0) / pairs.sum(axis=0),
                            "observed": observed_sums.sum(axis=0) / pairs.sum(axis=0), "n_pairs": pairs.sum(axis=0), "model": "all"})
    overall[["ci_low", "ci_high"]] = [interval(boot[:, rank]) for rank in ranks]

    # Signed bias, positive when the assessor overpredicts.
    difference = p - y
    boot_bias = weights @ difference / len(p)
    bias = pd.DataFrame({"model": ["all", *predicted.columns], "bias": [difference.mean(), *difference.mean(axis=0)]})
    bias[["ci_low", "ci_high"]] = [interval(boot_bias.mean(axis=1)), *[interval(boot_bias[:, m]) for m in range(p.shape[1])]]
    return detector_bins, overall, bias


def label(method):
    return f"Rubric v{method.split(':')[0]}" if method.endswith(":levels") else baseline_names.get(method, method)


parser = argparse.ArgumentParser()
parser.add_argument("versions", nargs="+", help="Rubric versions and/or baseline names, as given to evaluate_rubrics.py")
parser.add_argument("prompt_strategy", choices=PROMPT_STRATEGIES)
parser.add_argument("--partition", required=True, choices=PARTITIONS)
parser.add_argument("--annotator", help="Annotator selected in the evaluator run")
parser.add_argument("--predictor", choices=("isotonic", "ridge", "rf", "gb"), default="gb", help="Predictor of the evaluator run")
parser.add_argument("--bins", type=int, default=10, help="Quantile bins of each detector's predictions")
parser.add_argument("--bootstrap", type=int, default=1000)
args = parser.parse_args()

# Out-of-fold predictions written by evaluate_rubrics.py VERSIONS PROMPT --predictor PREDICTOR [--cv] [--annotator NAME],
# whose folder name is rebuilt here the same way. Only the given methods are read from it.
version = next(v for v in args.versions if v.isdigit())
leading = [f"v{v}".replace(":", "-") for v in args.versions if v.split(":")[0].isdigit() and v != version]
run_name = "_".join([*leading, args.predictor]) + ("" if args.prompt_strategy == "zeroshot" else f"_{args.prompt_strategy}")
run_name += "_cv" if args.partition == "locked_confirmation" else ""
run_dir = annotator_figure_dir(results_dir(version, args.partition, args.prompt_strategy) / "predictive_power" / run_name, args.annotator)
methods = [f"{v}:levels" if v.isdigit() else v for v in args.versions]
predictions = pd.read_csv(run_dir / "predictions.csv.gz", dtype={"image_id": str}).melt(
    id_vars=["dataset", "image_id", "cohort", "model", "score"], value_vars=methods, var_name="version", value_name="prediction")
name = f"calibration_{args.predictor}" + ("" if args.prompt_strategy == "zeroshot" else f"_{args.prompt_strategy}")
figure_dir = figures_dir(version, args.partition, args.annotator)
figure_dir.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(split_config_for_version(version)["seed"])

for cohort, cohort_frame in predictions.groupby("cohort"):
    # Every method shares the same image resamples, so their intervals are paired.
    n_images = len(cohort_frame[["dataset", "image_id"]].drop_duplicates())
    weights = rng.multinomial(n_images, np.full(n_images, 1 / n_images), size=args.bootstrap)
    results = {method: calibrate(frame, weights) for method, frame in cohort_frame.groupby("version", sort=False)}
    for method, (_, _, bias) in results.items():
        print(f"{cohort} / {label(method)}: {n_images} images, signed bias {bias.loc[0, 'bias']:+.4f} [{bias.loc[0, 'ci_low']:+.4f}, {bias.loc[0, 'ci_high']:+.4f}]")

    stem = figure_dir / (name + ("" if cohort == "random" else f"_{cohort}"))
    pd.concat([pd.concat([overall, detector_bins]).assign(method=method) for method, (detector_bins, overall, _) in results.items()]).to_csv(f"{stem}_bins.csv", index=False)
    pd.concat([bias.assign(method=method) for method, (_, _, bias) in results.items()]).to_csv(f"{stem}_bias.csv", index=False)

    if len(results) > 1:
        fig, ax = plt.subplots(figsize=(5.5, 5.5), layout="constrained")
        ax.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1)
        baselines = [method for method in results if not method.endswith(":levels")]
        for method, (_, overall, _) in results.items():
            rubric = method.endswith(":levels")
            index = 0 if rubric else baselines.index(method)
            ax.errorbar(overall["predicted"], overall["observed"], yerr=[overall["observed"] - overall["ci_low"], overall["ci_high"] - overall["observed"]],
                        marker="o" if rubric else baseline_markers[index % len(baseline_markers)], color=color if rubric else baseline_colors[index % len(baseline_colors)],
                        capsize=2, linewidth=2.2 if rubric else 1.4, markersize=7 if rubric else 5.5, markeredgecolor="white", elinewidth=1, zorder=3 if rubric else 2, label=label(method))
        ax.set(xlim=(0, 1), ylim=(0, 1), xticks=np.linspace(0, 1, 5), yticks=np.linspace(0, 1, 5), xlabel="Predicted S", ylabel="Observed S", aspect="equal")
        ax.grid(alpha=0.15)
        ax.legend(loc="upper left", fontsize=12, frameon=False)
        fig.savefig(f"{stem}.pdf")
        fig.savefig(f"{stem}.png", dpi=160)
        plt.close(fig)

    # Detector-level figures for the rubric: its curve over faint detector curves, and one panel per family.
    for method, (detector_bins, overall, _) in results.items():
        if not method.endswith(":levels"):
            continue
        other = "" if method == f"{version}:levels" else f"_v{method.split(':')[0]}"
        fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
        for model, table in detector_bins.groupby("model"):
            ax.plot(table["predicted"], table["observed"], color="grey", alpha=0.3, linewidth=0.7)
        ax.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1)
        ax.errorbar(overall["predicted"], overall["observed"], yerr=[overall["observed"] - overall["ci_low"], overall["ci_high"] - overall["observed"]],
                    marker="o", color=color, capsize=3, zorder=3, linewidth=2.2, markersize=7, markeredgecolor="white", elinewidth=1.5)
        ax.set(xlim=(0, 1), ylim=(0, 1), xticks=np.linspace(0, 1, 5), yticks=np.linspace(0, 1, 5), xlabel="Predicted S", ylabel="Observed S", aspect="equal")
        ax.grid(alpha=0.15)
        fig.savefig(f"{stem}_detectors{other}.pdf")
        fig.savefig(f"{stem}_detectors{other}.png", dpi=160)
        plt.close(fig)

        layout = (int(np.ceil(len(MODEL_FAMILIES) / 3)), 3)
        fig, axes = plt.subplots(*layout, figsize=(3.6 * layout[1], 3.6 * layout[0]), squeeze=False, layout="constrained")
        for ax, (family, models) in zip(axes.flat, MODEL_FAMILIES.items()):
            ax.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1)
            for model, model_color in zip(models, plt.cm.viridis(np.linspace(0.4, 0.95, len(models)))):
                table = detector_bins[detector_bins["model"].eq(model)]
                ax.plot(table["predicted"], table["observed"], marker="o", markersize=3.5, linewidth=1.3, color=model_color, label=model.removesuffix("-coco-torch"))
            ax.set(title=FAMILY_DISPLAY_NAMES[family], xlim=(0, 1), ylim=(0, 1), xticks=np.linspace(0, 1, 5), yticks=np.linspace(0, 1, 5), aspect="equal")
            ax.grid(alpha=0.15)
            if len(models) > 1:
                ax.legend(loc="upper left", fontsize=10, frameon=False)
        for ax in axes[:, 0]:
            ax.set_ylabel("Observed S")
        for ax in axes[-1]:
            ax.set_xlabel("Predicted S")
        for ax in list(axes.flat)[len(MODEL_FAMILIES):]:
            ax.set_visible(False)
        fig.savefig(f"{stem}_families{other}.pdf")
        fig.savefig(f"{stem}_families{other}.png", dpi=160)
        plt.close(fig)

print(f"Saved calibration to {figure_dir}")
