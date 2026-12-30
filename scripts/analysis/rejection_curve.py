import argparse
import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.assessor import interval
from common.experiment import (PARTITIONS, PROMPT_STRATEGIES, annotator_figure_dir, figures_dir, results_dir, split_config_for_version)

plt.rcParams.update({"font.size": 13, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 15})
color = "#FF6859"
baseline_colors = ["#2964a2", "#008477", "#823e91", "#ac5e0a", "#5f6b6d", "#b8860b"]
baseline_names = {"dinov2": "DINOv2", "resnet50": "ResNet-50", "ionescu": "Ionescu", "ic9600": "IC9600", "mllm_count": "Count", "mllm_direct": "Direct"}
coverages = np.round(np.arange(1, 101) / 100, 2)
highlighted = [0.9, 0.8, 0.7]


def retained_quality(scores, outcomes, weights):
    """Mean outcome of the images kept at each coverage when the highest scores are kept, for each row of image weights.

    Images with equal scores share the same fractional inclusion at the cut-off. Every row of weights sums to the
    number of images: a row of ones is the observed sample and multinomial rows are bootstrap resamples."""
    order = np.argsort(-scores, kind="stable")
    starts = np.flatnonzero(np.r_[True, scores[order][1:] != scores[order][:-1]])
    block_weight = np.add.reduceat(weights[:, order], starts, axis=1)
    block_sum = np.add.reduceat(weights[:, order] * outcomes[order], starts, axis=1)
    cumulative_weight, cumulative_sum = block_weight.cumsum(axis=1), block_sum.cumsum(axis=1)
    rows, blocks = block_weight.shape
    kept = coverages * len(scores)
    # Offsetting row r by r * (n + 1) keeps the flattened cumulative weights sorted, so one search finds every cut-off.
    offset = np.arange(rows)[:, None] * (len(scores) + 1)
    boundary = np.searchsorted((cumulative_weight + offset).ravel(), (kept + offset).ravel()).reshape(rows, -1) - np.arange(rows)[:, None] * blocks
    previous = np.maximum(boundary - 1, 0)
    before_weight = np.where(boundary > 0, np.take_along_axis(cumulative_weight, previous, axis=1), 0)
    before_sum = np.where(boundary > 0, np.take_along_axis(cumulative_sum, previous, axis=1), 0)
    fraction = (kept - before_weight) / np.take_along_axis(block_weight, boundary, axis=1)
    return (before_sum + fraction * np.take_along_axis(block_sum, boundary, axis=1)) / kept


def label(method):
    return f"Rubric v{method.split(':')[0]}" if method.endswith(":levels") else baseline_names.get(method, method)


parser = argparse.ArgumentParser()
parser.add_argument("versions", nargs="+", help="Rubric versions and/or baseline names, as given to evaluate_rubrics.py")
parser.add_argument("prompt_strategy", choices=PROMPT_STRATEGIES)
parser.add_argument("--partition", required=True, choices=PARTITIONS)
parser.add_argument("--annotator", help="Annotator selected in the evaluator run")
parser.add_argument("--predictor", choices=("isotonic", "ridge", "rf", "gb"), default="gb", help="Predictor of the evaluator run")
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
prefix = f"rejection_{args.predictor}" + ("" if args.prompt_strategy == "zeroshot" else f"_{args.prompt_strategy}")
figure_dir = figures_dir(version, args.partition, args.annotator)
figure_dir.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(split_config_for_version(version)["seed"])

for cohort, cohort_frame in predictions.groupby("cohort"):
    frames = dict(list(cohort_frame.groupby("version", sort=False)))
    methods = list(frames)
    observed = frames[methods[0]].pivot(index=["dataset", "image_id"], columns="model", values="score")
    y = observed.to_numpy()
    n_images, n_detectors = y.shape
    # Row 0 is the observed sample; the other rows are image resamples shared by every method, so differences are paired.
    weights = np.vstack([np.ones(n_images), rng.multinomial(n_images, np.full(n_images, 1 / n_images), size=args.bootstrap)])
    rankings = {method: frames[method].pivot(index=["dataset", "image_id"], columns="model", values="prediction").loc[observed.index, observed.columns].to_numpy()
                for method in methods}
    rankings["oracle"] = y

    curves, detector_rows = {}, []
    for name, scores in rankings.items():
        retained = np.stack([retained_quality(scores[:, j], y[:, j], weights) for j in range(n_detectors)])
        curves[name] = retained.mean(axis=0)
        for j, model in enumerate(observed.columns):
            for coverage in highlighted:
                k = np.flatnonzero(coverages == coverage)[0]
                detector_rows.append(dict(method=name, model=model, coverage=coverage, retained=retained[j, 0, k], gain_over_random=retained[j, 0, k] - y[:, j].mean()))
    random = weights @ y.mean(axis=1) / n_images
    curves["random"] = np.repeat(random[:, None], len(coverages), axis=1)
    assert all(np.allclose(curve[:, -1], random) for curve in curves.values()), "All curves must meet at full coverage"
    oracle_gain = curves["oracle"] - random[:, None]
    shares = {name: np.divide(curves[name] - random[:, None], oracle_gain, out=np.full(oracle_gain.shape, np.nan), where=oracle_gain > 0) for name in methods}
    aurc = {name: (1 - curve).mean(axis=1) for name, curve in curves.items()}

    curve_rows = []
    for name, curve in curves.items():
        for k, coverage in enumerate(coverages):
            gain = curve[:, k] - random
            share = shares[name][:, k] if name in shares else np.full(len(random), np.nan)
            curve_rows.append(dict(method=name, coverage=coverage, retained=curve[0, k], retained_ci_low=interval(curve[1:, k])[0], retained_ci_high=interval(curve[1:, k])[1],
                                   gain_over_random=gain[0], gain_ci_low=interval(gain[1:])[0], gain_ci_high=interval(gain[1:])[1],
                                   oracle_share=share[0], oracle_share_ci_low=interval(share[1:])[0], oracle_share_ci_high=interval(share[1:])[1]))
    comparison_rows = []
    for first, second in combinations(methods, 2):
        for coverage in highlighted:
            k = np.flatnonzero(coverages == coverage)[0]
            difference = curves[first][:, k] - curves[second][:, k]
            comparison_rows.append(dict(method_a=first, method_b=second, metric=f"retained_at_{coverage:g}", difference_a_minus_b=difference[0],
                                        ci_low=interval(difference[1:])[0], ci_high=interval(difference[1:])[1]))
        difference = aurc[first] - aurc[second]
        comparison_rows.append(dict(method_a=first, method_b=second, metric="aurc", difference_a_minus_b=difference[0],
                                    ci_low=interval(difference[1:])[0], ci_high=interval(difference[1:])[1]))

    stem = figure_dir / (prefix + ("" if cohort == "random" else f"_{cohort}"))
    pd.DataFrame(curve_rows).to_csv(f"{stem}_curve.csv", index=False)
    pd.DataFrame(comparison_rows).to_csv(f"{stem}_comparisons.csv", index=False)
    pd.DataFrame([dict(method=name, aurc=value[0], ci_low=interval(value[1:])[0], ci_high=interval(value[1:])[1]) for name, value in aurc.items()]).to_csv(f"{stem}_aurc.csv", index=False)
    pd.DataFrame(detector_rows).to_csv(f"{stem}_detectors.csv", index=False)
    k = np.flatnonzero(coverages == 0.8)[0]
    for name in methods:
        print(f"{cohort} / {label(name)}: retained S at 80% {curves[name][0, k]:.4f} (random {random[0]:.4f}, oracle {curves['oracle'][0, k]:.4f}), "
              f"share of oracle gain {shares[name][0, k]:.3f}, AURC {aurc[name][0]:.4f}")

    # Rejecting more than half of the images is not a realistic use, so the figure starts at 50% coverage;
    # AURC in the tables covers the full range.
    shown = coverages >= 0.5
    fig, ax = plt.subplots(figsize=(6.5, 5), layout="constrained")
    baselines = [method for method in methods if not method.endswith(":levels")]
    rubrics = [method for method in methods if method.endswith(":levels")]
    for name in methods:
        rubric = name.endswith(":levels")
        index = 0 if rubric else baselines.index(name)
        style = dict(color=color if rubric else baseline_colors[index % len(baseline_colors)], linewidth=2.2 if rubric else 1.4,
                     zorder=3 if rubric else 2, label="Rubric" if rubric and len(rubrics) == 1 else label(name))
        # Level bands would overlap even where paired differences are clear, so the figure shows estimates only;
        # paired intervals are in the comparisons table.
        ax.plot(coverages[shown], curves[name][0, shown], **style)
    ax.plot(coverages[shown], curves["oracle"][0, shown], color="black", linestyle=":", linewidth=1.6, label="Oracle")
    ax.axhline(random[0], color="grey", linestyle="--", linewidth=1.2, label="Random")
    ax.set(xlim=(0.5, 1), xticks=np.linspace(0.5, 1, 6), xticklabels=[f"{coverage:.0%}" for coverage in np.linspace(0.5, 1, 6)],
           xlabel="Coverage (images retained)", ylabel="Mean retained S")
    ax.grid(axis="y", alpha=0.15)
    ax.legend(loc="upper right", fontsize=12, frameon=False)
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png", dpi=160)
    plt.close(fig)

print(f"Saved rejection curves to {figure_dir}")
