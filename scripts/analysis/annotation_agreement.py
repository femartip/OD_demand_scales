import argparse
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.experiment import (PARTITIONS, PROMPT_STRATEGIES, REPO_ROOT, annotations_dir, load_experiment_config, load_manifest, load_split_config,
                               results_dir, split_config_for_version)


# Pairwise agreement between annotators, conditional on the images every annotator rated on every dimension.
STATUSES = ["level", "no_target", "unassessable", "parse_failure", "missing"]
LEVELS = np.arange(1, 6)


def pair_stats(a, b):
    difference = a - b
    return dict(exact=np.mean(difference == 0), within_one=np.mean(np.abs(difference) <= 1), mean_abs_difference=np.mean(np.abs(difference)),
                linear_kappa=cohen_kappa_score(a, b, labels=LEVELS, weights="linear"), signed_difference=np.mean(difference))


def run_status(run, name):
    status = run["annotation_status"].map({"completed": "level", "empty": "no_target", "unassessable": "unassessable", "failed": "parse_failure"}).fillna("missing")
    return status.mask(status.eq("level") & run[f"{name}_level"].isna(), "unassessable").to_numpy()


parser = argparse.ArgumentParser()
parser.add_argument("version")
parser.add_argument("prompt_strategy", choices=PROMPT_STRATEGIES)
parser.add_argument("--partition", required=True, choices=PARTITIONS)
parser.add_argument("--image-ids", type=Path, help="CSV of images selected for the main runs")
parser.add_argument("--annotators", nargs="+")
parser.add_argument("--bootstrap", type=int, default=1000)
args = parser.parse_args()

output_dir = results_dir(args.version, args.partition, args.prompt_strategy) / "annotation_agreement"
output_dir.mkdir(parents=True, exist_ok=True)
experiment = load_experiment_config(args.version)
selection = experiment.get(args.partition, {})
args.annotators = args.annotators or selection.get("annotators", ["qwen3.8-27b-q5", "qwen3.8-27b-q5_t0.7", "qwen3.8-27b-q5_t0.7_run2", "qwen3.8-27b-q5_t0.7_run3"])
if not args.image_ids and "main" in selection:
    args.image_ids = REPO_ROOT / selection["main"]
dimensions = list(experiment["rubric"]["prompts_separate"])
columns = [f"{name}_level" for name in dimensions]
manifest = load_manifest(args.partition, split_config=split_config_for_version(args.version), image_ids=args.image_ids)[["dataset", "image_id"]]
annotations = pd.read_csv(annotations_dir(args.version, args.partition) / f"v{args.version}_detection_{args.prompt_strategy}_dataset_gpt_difficulty.csv",
                          dtype={"image_id": str}, low_memory=False)
runs = [manifest.merge(annotations[annotations["annotator"].eq(annotator)], on=["dataset", "image_id"], how="left") for annotator in args.annotators]
assert all(len(run) == len(manifest) for run in runs)

# Keep status counts for the whole selected sample, including excluded images.
status_counts = []
for annotator, run in zip(args.annotators, runs):
    for name in dimensions:
        counts = pd.Series(run_status(run, name)).value_counts().reindex(STATUSES, fill_value=0)
        status_counts += [dict(dimension=name, annotator=annotator, status=s, count=c) for s, c in counts.items()]
pd.DataFrame(status_counts).to_csv(output_dir / "status_counts.csv", index=False)

common = np.all([run[columns].isin(range(1, 6)).all(axis=1) for run in runs], axis=0)
levels = {annotator: run.loc[common, columns].to_numpy().astype(int) for annotator, run in zip(args.annotators, runs)}
print(f"Common images: {common.sum()} / {len(manifest)}")

rng = np.random.default_rng(load_split_config()["seed"])
resamples = rng.integers(common.sum(), size=(args.bootstrap, common.sum()))

rows, confusion, boundaries, distribution = [], [], [], []
for d, name in enumerate(dimensions):
    for annotator in args.annotators:
        counts = pd.Series(levels[annotator][:, d]).value_counts().reindex(LEVELS, fill_value=0)
        distribution += [dict(dimension=name, annotator=annotator, level=l, count=c, percent=100 * c / common.sum()) for l, c in counts.items()]
    for first, second in combinations(args.annotators, 2):
        a, b = levels[first][:, d], levels[second][:, d]
        boot = pd.DataFrame([pair_stats(a[ids], b[ids]) for ids in resamples])
        for statistic, value in pair_stats(a, b).items():
            low, high = np.nanpercentile(boot[statistic], [2.5, 97.5])
            rows.append(dict(dimension=name, annotator_a=first, annotator_b=second, n_images=common.sum(), statistic=statistic, estimate=value,
                             ci_low=low, ci_high=high, undefined_resamples=boot[statistic].isna().sum()))
        table = pd.crosstab(pd.Categorical(a, LEVELS), pd.Categorical(b, LEVELS), dropna=False)
        confusion += [dict(dimension=name, annotator_a=first, annotator_b=second, level_a=la, level_b=lb, count=table.loc[la, lb]) for la in LEVELS for lb in LEVELS]
        # A pair crosses boundary b when one rating is at or below b and the other above it.
        boundaries += [dict(dimension=name, annotator_a=first, annotator_b=second, boundary=f"L{boundary}/L{boundary + 1}",
                            crossing=np.mean((a > boundary) != (b > boundary)), above_a=np.mean(a > boundary), above_b=np.mean(b > boundary))
                       for boundary in LEVELS[:-1]]
    print(name, "done", flush=True)

statistics = pd.DataFrame(rows)
statistics.to_csv(output_dir / "statistics.csv", index=False)
pd.DataFrame(confusion).to_csv(output_dir / "confusion_pairs.csv", index=False)
pd.DataFrame(boundaries).to_csv(output_dir / "boundary_crossings.csv", index=False)
pd.DataFrame(distribution).to_csv(output_dir / "level_distribution.csv", index=False)
pd.set_option("display.width", 250)
print(statistics.pivot_table(index=["dimension", "annotator_a", "annotator_b"], columns="statistic", values="estimate").round(3).to_string())
print(f"Saved to {output_dir}")
