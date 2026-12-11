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
from common.experiment import (PARTITIONS, PROMPT_STRATEGIES, REPO_ROOT, annotations_dir, load_experiment_config, load_manifest, load_split_config,split_config_for_version)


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
parser.add_argument("--annotator", default="qwen3.8-27b-q5_t0.7", help="Annotator name; its repeated runs are found as <annotator>_runN")
parser.add_argument("--bootstrap", type=int, default=1000)
args = parser.parse_args()

output_dir = REPO_ROOT / "outputs/analysis" / args.partition / f"v{args.version}_detection_{args.prompt_strategy}_annotation_stability__{args.annotator}"
output_dir.mkdir(parents=True, exist_ok=True)

dimensions = list(load_experiment_config(args.version)["rubric"]["prompts_separate"])
manifest = load_manifest(args.partition, split_config=split_config_for_version(args.version))[["dataset", "image_id"]]
annotations = pd.read_csv(annotations_dir(args.version, args.partition) / f"v{args.version}_detection_{args.prompt_strategy}_dataset_gpt_difficulty.csv", dtype={"image_id": str}, low_memory=False)
# Within-model stability: every independent sampling run of one annotator, compared per dimension.
RUNS = sorted((name for name in annotations["annotator"].unique() if re.fullmatch(re.escape(args.annotator) + r"(_run\d+)?", name)),key=lambda name: int(name.rsplit("_run", 1)[1]) if name != args.annotator else 1)
assert len(RUNS) > 1, f"Found fewer than two runs of {args.annotator}"
print("runs:", RUNS)
PAIRS = {f"{a + 1}-{b + 1}": (a, b) for a, b in combinations(range(len(RUNS)), 2)}
# Align on image identity against the full manifest, so an image absent from a run shows up as missing.
runs = [manifest.merge(annotations[annotations["annotator"].eq(run)], on=["dataset", "image_id"], how="left") for run in RUNS]
assert all(len(run) == len(manifest) for run in runs)

levels = {name: np.column_stack([run[f"{name}_level"].to_numpy(float) for run in runs]) for name in dimensions}
status = {name: np.column_stack([run_status(run, name) for run in runs]) for name in dimensions}
valid = {name: (status[name] == "level").all(axis=1) for name in dimensions}
# Matching failures are not agreement: all runs must give the same substantive status.
status_agree = {name: (status[name] == status[name][:, :1]).all(axis=1) & np.isin(status[name][:, 0], STATUSES[:3]) for name in dimensions}

# One image draw per resample keeps each image's ratings and statuses together.
rng = np.random.default_rng(load_split_config()["seed"])
resamples = rng.integers(len(manifest), size=(args.bootstrap, len(manifest)))

rows = []
for name in dimensions:
    estimate = level_stats(levels[name][valid[name]].astype(int)) | {("joint", "status_all_runs"): status_agree[name].mean()}
    boot = pd.DataFrame([level_stats(levels[name][ids][valid[name][ids]].astype(int)) | {("joint", "status_all_runs"): status_agree[name][ids].mean()}
                         for ids in resamples])
    for (pair, statistic), value in estimate.items():
        rows.append(dict(dimension=name, pair=pair, statistic=statistic, valid_n=valid[name].sum(), estimate=value,
                         ci_low=np.nanpercentile(boot[pair, statistic], 2.5), ci_high=np.nanpercentile(boot[pair, statistic], 97.5),
                         undefined_resamples=boot[pair, statistic].isna().sum()))
    print(name, "done")
statistics = pd.DataFrame(rows)
statistics.to_csv(output_dir / "statistics.csv", index=False)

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
