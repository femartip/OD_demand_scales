import argparse
import hashlib
from itertools import combinations, permutations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from assessor import fit_ridge, interval, risk_auc, skill

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.experiment import (PARTITIONS, PROMPT_STRATEGIES, REPO_ROOT, annotations_dir, load_experiment_config, load_manifest, object_detection_root,
                               split_config_for_version)


# Does repeating the annotation change the ridge assessor's predictions? 1A refits on each annotator's levels;
# 1B keeps each annotator's fitted assessors and only swaps the levels it predicts from.
parser = argparse.ArgumentParser()
parser.add_argument("version")
parser.add_argument("prompt_strategy", choices=PROMPT_STRATEGIES)
parser.add_argument("--partition", required=True, choices=PARTITIONS)
parser.add_argument("--annotators", nargs="+", default=["qwen3.8-27b-q5", "qwen3.8-27b-q5_t0.7", "qwen3.8-27b-q5_t0.7_run2", "qwen3.8-27b-q5_t0.7_run3"])
parser.add_argument("--failure-thresholds", nargs="+", type=float, default=[0.25, 0.5, 0.75])
parser.add_argument("--bootstrap", type=int, default=1000)
args = parser.parse_args()

output_dir = REPO_ROOT / "outputs/analysis" / args.partition / f"v{args.version}_detection_{args.prompt_strategy}_annotation_sensitivity"
output_dir.mkdir(parents=True, exist_ok=True)
config = split_config_for_version(args.version)
dimensions = list(load_experiment_config(args.version)["rubric"]["prompts_separate"])
columns = [f"{name}_level" for name in dimensions]

# One common image set: valid levels on every dimension for every annotator.
images = load_manifest(args.partition, split_config=config)[["dataset", "image_id"]]
annotations = pd.read_csv(annotations_dir(args.version, args.partition) / f"v{args.version}_detection_{args.prompt_strategy}_dataset_gpt_difficulty.csv",
                          dtype={"image_id": str}, low_memory=False)
coverage, n_manifest = [], len(images)
for annotator in args.annotators:
    levels = annotations[annotations["annotator"].eq(annotator)]
    valid = levels[columns].isin(range(1, 6)).all(axis=1)
    coverage.append(dict(annotator=annotator, n_manifest=n_manifest, n_annotations=len(levels), n_valid=int(valid.sum()),
                         **levels["annotation_status"].value_counts().to_dict()))
    levels = levels.loc[valid, ["dataset", "image_id", *columns]].rename(columns={column: f"{annotator}:{column}" for column in columns})
    images = images.merge(levels, on=["dataset", "image_id"], validate="one_to_one")
images = images.sort_values(["dataset", "image_id"]).reset_index(drop=True)
coverage = pd.DataFrame(coverage).assign(n_common=len(images))
coverage.to_csv(output_dir / "coverage.csv", index=False)
print(coverage.to_string())

evaluation = pd.read_csv(object_detection_root(args.partition) / "detection_difficulty.csv", dtype={"image_id": str})
scores = evaluation.pivot(index=["dataset", "image_id"], columns="model", values="detection_quality")
scores = scores.loc[pd.MultiIndex.from_frame(images[["dataset", "image_id"]])]
assert scores.notna().all().all(), "Every shared image must have a score for every detector"
y = scores.to_numpy()
x = {annotator: images[[f"{annotator}:{column}" for column in columns]].to_numpy(dtype=float) for annotator in args.annotators}

# Same identity-keyed outer folds as evaluate_rubrics.py.
fold_of = images["image_id"].map(lambda image_id: int(hashlib.sha256(f"{config['seed']}:{image_id}".encode()).hexdigest(), 16) % 5).to_numpy()
baseline = np.zeros_like(y)
for fold in range(5):
    baseline[fold_of == fold] = y[fold_of != fold].mean(axis=0)
fits = {}
for annotator in args.annotators:
    fits[annotator] = [fit_ridge(x[annotator][fold_of != fold], y[fold_of != fold], config["seed"])[:2] for fold in range(5)]
    print(f"{annotator}: fitted 5 folds", flush=True)


def predict(reference, substitute):
    predicted = np.zeros_like(y)
    for fold, (coefficients, intercepts) in enumerate(fits[reference]):
        test = fold_of == fold
        predicted[test] = np.clip(x[substitute][test] @ coefficients + intercepts, 0, 1)
    return predicted


def contributions(reference, substitute):
    # Coefficients are in level units (beta / training-fold scale), so before clipping each dimension
    # moves the prediction by coefficient times level change. Averaged over detectors in absolute value.
    contribution = np.zeros((len(y), len(columns)))
    for fold, (coefficients, _) in enumerate(fits[reference]):
        test = fold_of == fold
        contribution[test] = np.abs((x[substitute][test] - x[reference][test])[:, :, None] * coefficients).mean(axis=2)
    return contribution


rng = np.random.default_rng(config["seed"])
sample = rng.integers(len(y), size=(args.bootstrap, len(y)))
baseline_mse = ((y - baseline) ** 2).mean(axis=1)


def performance(predicted, auroc=False):
    # Aggregated over detectors exactly as in evaluate_rubrics.py, and again inside every resample.
    mse = ((y - predicted) ** 2).mean(axis=1)
    values = dict(rmse=np.sqrt(mse.mean()), mse_skill=skill(mse.mean(), baseline_mse.mean()).item())
    boots = dict(rmse=np.sqrt(mse[sample].mean(axis=1)), mse_skill=skill(mse[sample].mean(axis=1), baseline_mse[sample].mean(axis=1)))
    for threshold in args.failure_thresholds if auroc else []:
        failed = y < threshold
        aucs = np.array([risk_auc(-predicted[:, m], failed[:, m]).item() for m in range(y.shape[1])])
        keep = np.flatnonzero(np.isfinite(aucs))
        values[f"auroc_{threshold:g}"] = aucs[keep].mean()
        boots[f"auroc_{threshold:g}"] = np.mean([risk_auc(-predicted[sample, m], failed[sample, m]) for m in keep], axis=0)
    return values, boots


def change(first, second):
    return np.abs(first - second).mean(axis=1)


def describe(values, prefix):
    return {f"{prefix}_median": np.median(values), f"{prefix}_p95": np.quantile(values, 0.95), f"{prefix}_max": values.max()} if len(values) else {}


# 1A: refit on each annotator's levels.
refits = {annotator: predict(annotator, annotator) for annotator in args.annotators}
performances = {annotator: performance(refits[annotator], auroc=True) for annotator in args.annotators}
refit_summary, refit_comparisons = [], []
for annotator, (values, boots) in performances.items():
    for metric, value in values.items():
        low, high = interval(boots[metric])
        refit_summary.append(dict(annotator=annotator, n_images=len(y), metric=metric, estimate=value, ci_low=low, ci_high=high))
for first, second in combinations(args.annotators, 2):
    moved = change(refits[second], refits[first])
    for metric, value in performances[first][0].items():
        low, high = interval(performances[second][1][metric] - performances[first][1][metric])
        refit_comparisons.append(dict(annotator_a=first, annotator_b=second, metric=metric, difference_b_minus_a=performances[second][0][metric] - value,
                                      ci_low=low, ci_high=high, **describe(moved, "prediction_change")))

# 1B: fixed assessor, substituted annotations; every annotator takes a turn as the reference.
substitution, dimension_contributions = [], []
for reference, substitute in permutations(args.annotators, 2):
    predicted = predict(reference, substitute)
    moved = change(predicted, refits[reference])
    identical = (x[reference] == x[substitute]).all(axis=1)
    row = dict(reference=reference, substitute=substitute, n_images=len(y), identical_levels=identical.mean(), unchanged_predictions=(moved < 1e-9).mean(),
               **describe(moved, "change"), **describe(moved[~identical], "change_differing"))
    values, boots = performance(predicted)
    for metric, value in values.items():
        low, high = interval(boots[metric] - performances[reference][1][metric])
        row.update({f"{metric}_reference": performances[reference][0][metric], f"{metric}_substituted": value,
                    f"{metric}_difference": value - performances[reference][0][metric], f"{metric}_difference_ci_low": low, f"{metric}_difference_ci_high": high})
    substitution.append(row)
    contribution = contributions(reference, substitute)
    dimension_contributions += [dict(reference=reference, substitute=substitute, dimension=name, mean_abs_contribution=contribution[:, d].mean(),
                                     mean_abs_contribution_differing=contribution[~identical, d].mean()) for d, name in enumerate(dimensions)]

for name, table in [("refit_summary", refit_summary), ("refit_comparisons", refit_comparisons),
                    ("substitution", substitution), ("contributions", dimension_contributions)]:
    pd.DataFrame(table).to_csv(output_dir / f"{name}.csv", index=False)
pd.set_option("display.width", 250)
print(pd.DataFrame(refit_summary).round(4).to_string())
print(pd.DataFrame(substitution).round(4).to_string())
print(f"Saved to {output_dir}")
print("Intervals use paired image bootstraps conditional on the fitted predictions.")
