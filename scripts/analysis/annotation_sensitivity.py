import argparse
import hashlib
from itertools import combinations, permutations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.assessor import fit_ridge, interval, risk_auc, skill
from common.experiment import (PARTITIONS, PROMPT_STRATEGIES, REPO_ROOT, annotations_dir, load_experiment_config, load_manifest, object_detection_root,
                               results_dir, split_config_for_version)


# Does repeating the annotation change the ridge assessor's predictions? 1A refits on each annotator's levels;
# 1B keeps each annotator's fitted assessors and only swaps the levels it predicts from.
parser = argparse.ArgumentParser()
parser.add_argument("version")
parser.add_argument("prompt_strategy", choices=PROMPT_STRATEGIES)
parser.add_argument("--partition", required=True, choices=PARTITIONS)
parser.add_argument("--image-ids", type=Path, help="CSV of images selected for the main runs")
parser.add_argument("--ablations", action="store_true", help="Refit with each dimension alone and with each dimension removed")
parser.add_argument("--annotators", nargs="+")
parser.add_argument("--failure-thresholds", nargs="+", type=float, default=[0.25, 0.5, 0.75])
parser.add_argument("--bootstrap", type=int, default=1000)
args = parser.parse_args()

root = results_dir(args.version, args.partition, args.prompt_strategy)
prediction_dir = root / "predictive_power"
sensitivity_dir = root / "sensitivity"
prediction_dir.mkdir(parents=True, exist_ok=True)
sensitivity_dir.mkdir(parents=True, exist_ok=True)
experiment = load_experiment_config(args.version)
selection = experiment.get(args.partition, {})
args.annotators = args.annotators or selection.get("annotators", ["qwen3.8-27b-q5", "qwen3.8-27b-q5_t0.7", "qwen3.8-27b-q5_t0.7_run2", "qwen3.8-27b-q5_t0.7_run3"])
if not args.image_ids and "main" in selection:
    args.image_ids = REPO_ROOT / selection["main"]
config = split_config_for_version(args.version)
dimensions = list(experiment["rubric"]["prompts_separate"])
columns = [f"{name}_level" for name in dimensions]

# One common image set: valid levels on every dimension for every annotator.
images = load_manifest(args.partition, split_config=config, image_ids=args.image_ids)[["dataset", "image_id"]]
annotations = pd.read_csv(annotations_dir(args.version, args.partition) / f"v{args.version}_detection_{args.prompt_strategy}_dataset_gpt_difficulty.csv",
                          dtype={"image_id": str}, low_memory=False)
annotations = annotations.merge(images, on=["dataset", "image_id"], validate="many_to_one")
coverage, n_manifest = [], len(images)
for annotator in args.annotators:
    levels = annotations[annotations["annotator"].eq(annotator)]
    valid = levels[columns].isin(range(1, 6)).all(axis=1)
    coverage.append(dict(annotator=annotator, n_manifest=n_manifest, n_annotations=len(levels), n_missing=n_manifest-len(levels), n_valid=int(valid.sum()),
                         **levels["annotation_status"].value_counts().to_dict()))
    levels = levels.loc[valid, ["dataset", "image_id", *columns]].rename(columns={column: f"{annotator}:{column}" for column in columns})
    images = images.merge(levels, on=["dataset", "image_id"], validate="one_to_one")
images = images.sort_values(["dataset", "image_id"]).reset_index(drop=True)
images[["dataset", "image_id"]].to_csv(prediction_dir / "common_images.csv", index=False)
coverage = pd.DataFrame(coverage).assign(n_common=len(images))
coverage.to_csv(prediction_dir / "coverage.csv", index=False)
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


def fit(features):
    return [fit_ridge(features[fold_of != fold], y[fold_of != fold], config["seed"])[:2] for fold in range(5)]


def predict(models, features):
    predicted = np.zeros_like(y)
    for fold, (coefficients, intercepts) in enumerate(models):
        test = fold_of == fold
        predicted[test] = np.clip(features[test] @ coefficients + intercepts, 0, 1)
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
    mae = np.abs(y - predicted).mean(axis=1)
    boot_mse = mse[sample].mean(axis=1)
    values = dict(rmse=np.sqrt(mse.mean()), mae=mae.mean(), mse_skill=skill(mse.mean(), baseline_mse.mean()).item())
    boots = dict(rmse=np.sqrt(boot_mse), mae=mae[sample].mean(axis=1), mse_skill=skill(boot_mse, baseline_mse[sample].mean(axis=1)))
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
fits = {annotator: fit(x[annotator]) for annotator in args.annotators}
refits = {annotator: predict(fits[annotator], x[annotator]) for annotator in args.annotators}
print(f"Training-mean baseline RMSE: {np.sqrt(baseline_mse.mean()):.4f}", flush=True)
performances = {annotator: performance(refits[annotator], auroc=True) for annotator in args.annotators}
refit_summary, refit_comparisons = [], []
for annotator, (values, boots) in performances.items():
    for metric, value in values.items():
        low, high = interval(boots[metric])
        refit_summary.append(dict(annotator=annotator, n_images=len(y), n_models=y.shape[1], baseline_rmse=np.sqrt(baseline_mse.mean()),
                                  metric=metric, estimate=value, ci_low=low, ci_high=high))
for first, second in combinations(args.annotators, 2):
    moved = change(refits[second], refits[first])
    for metric, value in performances[first][0].items():
        low, high = interval(performances[second][1][metric] - performances[first][1][metric])
        refit_comparisons.append(dict(annotator_a=first, annotator_b=second, metric=metric, difference_b_minus_a=performances[second][0][metric] - value,
                                      ci_low=low, ci_high=high, **describe(moved, "prediction_change")))

# 1B: fixed assessor, substituted annotations; every annotator takes a turn as the reference.
substitution, dimension_contributions = [], []
for reference, substitute in permutations(args.annotators, 2):
    predicted = predict(fits[reference], x[substitute])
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

summary = pd.DataFrame(refit_summary)
summary.to_csv(prediction_dir / "refit_summary.csv", index=False)
metrics = summary.pivot(index="annotator", columns="metric", values="estimate")
metrics.sort_values("mse_skill", ascending=False).to_csv(prediction_dir / "prediction.csv")
pd.DataFrame(refit_comparisons).to_csv(prediction_dir / "refit_comparisons.csv", index=False)
pd.DataFrame(substitution).to_csv(sensitivity_dir / "substitution.csv", index=False)
pd.DataFrame(dimension_contributions).to_csv(sensitivity_dir / "contributions.csv", index=False)

if args.ablations:
    rows = []
    for annotator, features in x.items():
        full, boot = performances[annotator]
        for j, dimension in enumerate(dimensions):
            alone, rest = features[:, [j]], np.delete(features, j, axis=1)
            single, single_boot = performance(predict(fit(alone), alone))
            reduced, reduced_boot = performance(predict(fit(rest), rest))
            low, high = interval(boot["mse_skill"] - reduced_boot["mse_skill"])
            single_low, single_high = interval(single_boot["mse_skill"])
            rows.append(dict(annotator=annotator, dimension=dimension, n_images=len(y), skill_alone=single["mse_skill"],
                             alone_ci_low=single_low, alone_ci_high=single_high, skill_without=reduced["mse_skill"],
                             skill_gain=full["mse_skill"] - reduced["mse_skill"], ci_low=low, ci_high=high))
    pd.DataFrame(rows).to_csv(prediction_dir / "ablations.csv", index=False)
pd.set_option("display.width", 250)
print(summary.round(4).to_string())
print(pd.DataFrame(substitution).round(4).to_string())
print(f"Saved to {prediction_dir} and {sensitivity_dir}")
print("Intervals use paired image bootstraps conditional on the fitted predictions.")
