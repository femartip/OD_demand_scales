import argparse
import re
from itertools import combinations
from pathlib import Path
import sys

import krippendorff
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.experiment import (PARTITIONS, PROMPT_STRATEGIES, REPO_ROOT, annotations_dir, load_experiment_config, load_manifest, load_split_config,
                               results_dir, split_config_for_version)


STATUSES = ["level", "no_target", "unassessable", "parse_failure", "missing"]
LEVELS = np.arange(1, 6)


def level_stats(x):
    stats = {("joint", "alpha"): krippendorff.alpha(reliability_data=x.T, value_domain=LEVELS, level_of_measurement="ordinal"),
             ("joint", "all_runs"): np.mean((x == x[:, :1]).all(axis=1))}
    for pair, (a, b) in PAIRS.items():
        difference = np.abs(x[:, a] - x[:, b])
        stats[pair, "exact"] = np.mean(difference == 0)
        stats[pair, "within_one"] = np.mean(difference <= 1)
        stats[pair, "mean_abs_difference"] = np.mean(difference)
        stats[pair, "linear_kappa"] = cohen_kappa_score(x[:, a], x[:, b], labels=LEVELS, weights="linear")
    for statistic in ("exact", "within_one", "mean_abs_difference", "linear_kappa"):
        stats["mean", statistic] = np.mean([stats[pair, statistic] for pair in PAIRS])
    return stats


def run_status(run, name):
    status = run["annotation_status"].map({"completed": "level", "empty": "no_target", "unassessable": "unassessable", "failed": "parse_failure"}).fillna("missing")
    return status.mask(status.eq("level") & run[f"{name}_level"].isna(), "unassessable").to_numpy()


parser = argparse.ArgumentParser()
parser.add_argument("version")
parser.add_argument("prompt_strategy", choices=PROMPT_STRATEGIES)
parser.add_argument("--partition", required=True, choices=PARTITIONS)
parser.add_argument("--image-ids", type=Path, help="CSV of images selected for repeat annotation")
parser.add_argument("--common-ids", type=Path, help="Compare levels on shared complete images while retaining all selected images for status counts")
parser.add_argument("--annotator", help="Limit stability to one annotator and its <annotator>_runN repeats")
parser.add_argument("--bootstrap", type=int, default=1000)
args = parser.parse_args()

root = results_dir(args.version, args.partition, args.prompt_strategy) / "stability"
root.mkdir(parents=True, exist_ok=True)
experiment = load_experiment_config(args.version)
selection = experiment.get(args.partition, {})
annotators = [args.annotator] if args.annotator else selection.get("annotators", ["qwen3.8-27b-q5_t0.7"])
if not args.image_ids and "repeats" in selection:
    args.image_ids = REPO_ROOT / selection["repeats"]
dimensions = list(experiment["rubric"]["prompts_separate"])
manifest = load_manifest(args.partition, split_config=split_config_for_version(args.version), image_ids=args.image_ids)[["dataset", "image_id"]]
annotations = pd.read_csv(annotations_dir(args.version, args.partition) / f"v{args.version}_detection_{args.prompt_strategy}_dataset_gpt_difficulty.csv", dtype={"image_id": str}, low_memory=False)

run_names = {}
for annotator in annotators:
    names = [name for name in annotations["annotator"].unique() if re.fullmatch(re.escape(annotator) + r"(_run\d+)?", name)]
    run_names[annotator] = sorted(names, key=lambda name: int(name.rsplit("_run", 1)[1]) if name != annotator else 1)
    assert len(names) > 1, f"Found fewer than two runs of {annotator}"

# Match level comparisons across models. Status counts still use the full repeat sample.
shared = np.ones(len(manifest), dtype=bool)
if args.common_ids:
    shared = manifest["image_id"].isin(pd.read_csv(args.common_ids, dtype=str)["image_id"]).to_numpy()
if len(annotators) > 1:
    columns = [f"{name}_level" for name in dimensions]
    runs = [run for names in run_names.values() for run in names]
    ratings = annotations.pivot(index=["dataset", "image_id"], columns="annotator", values=columns)
    ratings = ratings.reindex(index=pd.MultiIndex.from_frame(manifest), columns=pd.MultiIndex.from_product([columns, runs]))
    shared &= ratings.isin(LEVELS).all(axis=1).to_numpy()
    manifest.loc[shared, ["image_id"]].to_csv(root / "common_repeats.csv", index=False)

# One image draw per resample keeps each image's ratings and statuses together.
rng = np.random.default_rng(load_split_config()["seed"])
resamples = rng.integers(len(manifest), size=(args.bootstrap, len(manifest)))

summaries, draws = {}, {}
for annotator, RUNS in run_names.items():
    output_dir = root / annotator
    output_dir.mkdir(parents=True, exist_ok=True)
    print("runs:", RUNS)
    PAIRS = {f"{a + 1}-{b + 1}": (a, b) for a, b in combinations(range(len(RUNS)), 2)}
    # Align on the selected images so a missing response remains visible.
    runs = [manifest.merge(annotations[annotations["annotator"].eq(run)], on=["dataset", "image_id"], how="left") for run in RUNS]
    assert all(len(run) == len(manifest) for run in runs)

    levels = {name: np.column_stack([run[f"{name}_level"].to_numpy(float) for run in runs]) for name in dimensions}
    status = {name: np.column_stack([run_status(run, name) for run in runs]) for name in dimensions}
    valid = {name: shared & (status[name] == "level").all(axis=1) for name in dimensions}
    # Matching failures are not agreement: all runs must give the same substantive status.
    status_agree = {name: (status[name] == status[name][:, :1]).all(axis=1) & np.isin(status[name][:, 0], STATUSES[:3]) for name in dimensions}

    rows = []
    alpha_draws = {}
    for name in dimensions:
        estimate = level_stats(levels[name][valid[name]].astype(int)) | {("joint", "status_all_runs"): status_agree[name].mean()}
        boot = pd.DataFrame([level_stats(levels[name][ids][valid[name][ids]].astype(int)) | {("joint", "status_all_runs"): status_agree[name][ids].mean()}
                             for ids in resamples])
        alpha_draws[name] = boot["joint", "alpha"]
        for (pair, statistic), value in estimate.items():
            rows.append(dict(dimension=name, pair=pair, statistic=statistic, valid_n=valid[name].sum(), estimate=value,
                             ci_low=np.nanpercentile(boot[pair, statistic], 2.5), ci_high=np.nanpercentile(boot[pair, statistic], 97.5),
                             undefined_resamples=boot[pair, statistic].isna().sum()))
        print(name, "done")
    statistics = pd.DataFrame(rows)
    statistics.to_csv(output_dir / "statistics.csv", index=False)
    pd.DataFrame(alpha_draws).to_csv(output_dir / "alpha_draws.csv", index=False)

    summary = statistics[statistics["pair"].isin(["joint", "mean"])].pivot(index=["dimension", "valid_n"], columns="statistic", values=["estimate", "ci_low", "ci_high"])
    summary.columns = [f"{statistic}_{value}" for value, statistic in summary.columns]
    order = ["alpha", "exact", "within_one", "mean_abs_difference", "linear_kappa", "all_runs", "status_all_runs"]
    summary = summary[[f"{statistic}_{value}" for statistic in order for value in ("estimate", "ci_low", "ci_high")]].reindex(dimensions, level=0).reset_index()
    summary.to_csv(output_dir / "summary.csv", index=False)
    print(summary.round(3).to_string())

    status_counts, status_pairs, distribution, boundaries, confusion = [], [], [], [], []
    for name in dimensions:
        for r, run in enumerate(RUNS):
            counts = pd.Series(status[name][:, r]).value_counts().reindex(STATUSES, fill_value=0)
            status_counts += [dict(dimension=name, run=run, status=s, count=c) for s, c in counts.items()]
            counts = pd.Series(levels[name][valid[name], r].astype(int)).value_counts().reindex(LEVELS, fill_value=0)
            distribution += [dict(dimension=name, run=run, level=l, count=c, percent=100 * c / valid[name].sum()) for l, c in counts.items()]
        x = levels[name][valid[name]].astype(int)
        for pair, (a, b) in PAIRS.items():
            table = pd.crosstab(pd.Categorical(status[name][:, a], STATUSES), pd.Categorical(status[name][:, b], STATUSES), dropna=False)
            status_pairs += [dict(dimension=name, pair=pair, status_a=sa, status_b=sb, count=table.loc[sa, sb]) for sa in STATUSES for sb in STATUSES]
            table = pd.crosstab(pd.Categorical(x[:, a], LEVELS), pd.Categorical(x[:, b], LEVELS), dropna=False)
            confusion += [dict(dimension=name, pair=pair, level_a=la, level_b=lb, count=table.loc[la, lb]) for la in LEVELS for lb in LEVELS]
        for boundary in LEVELS[:-1]:
            # A pair crosses boundary b when one rating is at or below b and the other above it.
            crossing = {f"crossing_{pair}": np.mean((x[:, a] > boundary) != (x[:, b] > boundary)) for pair, (a, b) in PAIRS.items()}
            boundaries.append(dict(dimension=name, boundary=f"L{boundary}/L{boundary + 1}", **crossing, crossing_mean=np.mean(list(crossing.values())),
                                   **{f"above_{run}": np.mean(x[:, r] > boundary) for r, run in enumerate(RUNS)}))
    pd.DataFrame(status_counts).to_csv(output_dir / "status_counts.csv", index=False)
    pd.DataFrame(status_pairs).to_csv(output_dir / "status_pairs.csv", index=False)
    pd.DataFrame(distribution).to_csv(output_dir / "level_distribution.csv", index=False)
    pd.DataFrame(boundaries).to_csv(output_dir / "boundary_crossings.csv", index=False)
    confusion = pd.DataFrame(confusion)
    confusion.to_csv(output_dir / "confusion_pairs.csv", index=False)

    # Pooled symmetric matrix: every pair contributes both orderings.
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, name in zip(axes.flat, dimensions):
        pooled = confusion[confusion["dimension"].eq(name)].pivot_table(index="level_a", columns="level_b", values="count", aggfunc="sum").to_numpy()
        pooled = pooled + pooled.T
        ax.imshow(pooled, cmap="Blues")
        for i in range(5):
            for j in range(5):
                ax.text(j, i, pooled[i, j], ha="center", va="center", fontsize=8, color="white" if pooled[i, j] > pooled.max() / 2 else "black")
        ax.set(title=name, xticks=range(5), yticks=range(5), xticklabels=[f"L{l}" for l in LEVELS], yticklabels=[f"L{l}" for l in LEVELS])
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_pooled.pdf")
    plt.close(fig)

    distribution = pd.DataFrame(distribution)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=True)
    for ax, name in zip(axes.flat, dimensions):
        for r, run in enumerate(RUNS):
            subset = distribution[distribution["dimension"].eq(name) & distribution["run"].eq(run)]
            ax.bar(subset["level"] + (r - (len(RUNS) - 1) / 2) * 0.8 / len(RUNS), subset["percent"], width=0.8 / len(RUNS), label=run)
        ax.set(title=name, xticks=LEVELS, xticklabels=[f"L{l}" for l in LEVELS], ylabel="% of valid images")
    axes.flat[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output_dir / "level_distribution.pdf")
    plt.close(fig)
    summaries[annotator] = summary.set_index("dimension")
    draws[annotator] = pd.DataFrame(alpha_draws)

if len(annotators) > 1:
    pd.concat(summaries, names=["annotator", "dimension"]).to_csv(root / "stability.csv")
    comparisons = []
    for first, second in combinations(annotators, 2):
        change = draws[second] - draws[first]
        difference = summaries[second]["alpha_estimate"] - summaries[first]["alpha_estimate"]
        comparisons.append(pd.DataFrame(dict(annotator_a=first, annotator_b=second, difference_b_minus_a=difference,
                                             ci_low=change.quantile(0.025), ci_high=change.quantile(0.975))))
    pd.concat(comparisons).to_csv(root / "alpha_comparisons.csv", index_label="dimension")
print(f"Saved to {root}")
