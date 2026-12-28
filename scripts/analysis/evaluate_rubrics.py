import argparse
import hashlib
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from joblib import dump

from ionescu import first_stage, fit_ionescu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.assessor import (fit_forest, fit_gb, fit_mapping, fit_ridge, fit_shared_gb, fit_shared_ridge, forest_predict, gb_predict,
                             interval, risk_auc, shared_gb_predict, skill)
from common.experiment import annotator_figure_dir, results_dir
from common.experiment import (PARTITIONS, PROMPT_STRATEGIES, REPO_ROOT, annotations_dir, baselines_dir, load_experiment_config, load_manifest, load_split_config, object_detection_root,split_config_for_version)


def level_path(name, partition, prompt_strategy):
    # A numeric name is a rubric version; anything else is a baseline from scripts/baselines.
    if name.isdigit():
        return annotations_dir(name, partition) / f"v{name}_detection_{prompt_strategy}_dataset_gpt_difficulty.csv"
    return baselines_dir(partition) / f"{name}.csv"


def auc(levels, failures):
    # Pair-count AUROC for five ordinal scores, including half credit for ties.
    # Leading dimensions allow the same calculation on bootstrap samples.
    positive = np.stack([np.sum((levels == l) & failures, axis=-1) for l in range(1, 6)], axis=-1)
    negative = np.stack([np.sum((levels == l) & ~failures, axis=-1) for l in range(1, 6)], axis=-1)
    pairs = positive.sum(axis=-1) * negative.sum(axis=-1)
    wins = (positive * (negative.cumsum(axis=-1) - negative / 2)).sum(axis=-1)
    return np.divide(wins, pairs, out=np.full(np.shape(pairs), np.nan), where=pairs > 0)


# A rubric version declares its own dimensions, so adding one needs no change here. Versions
# before v19 have no table and use the original six. Abundance and scale must stay first, since
# the abundance-and-scale feature sets take the leading pair.
DEFAULT_DIMENSIONS = ("target_abundance", "target_scale", "target_visibility", "instance_separation", "image_degradation", "appearance_atypicality")


def rubric_dimensions(version):
    separate = load_experiment_config(version)["rubric"].get("prompts_separate")
    return tuple(separate) if separate else DEFAULT_DIMENSIONS


DIMENSIONS = tuple(dict.fromkeys(name for path in sorted((REPO_ROOT / "configs/experiments").glob("v*.toml"))
                                 for name in rubric_dimensions(path.stem.removeprefix("v"))))
# High-capacity references: cached frozen features used directly, with no interpretable stage.
EMBEDDINGS = ("resnet50", "dinov2")
# Predictors that map a feature vector to a score, as opposed to one level to a score.
REGRESSORS = ("ridge", "rf", "gb")


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("versions", nargs="+", help="Rubric versions and/or baseline names")
parser.add_argument("prompt_strategy", choices=PROMPT_STRATEGIES)
parser.add_argument("--partition", required=True, choices=PARTITIONS)
parser.add_argument("--failure-thresholds", nargs="+", type=float, default=[0.25, 0.5, 0.75])
parser.add_argument("--bootstrap", type=int, default=1000)
parser.add_argument("--cv", "--cross-validation", action="store_true", help="Run five-fold cross-validation on this partition")
parser.add_argument("--predictor", choices=("isotonic", *REGRESSORS), default="isotonic")
parser.add_argument("--features", nargs="+", choices=("levels", "levels-and-fractions", "abundance-and-scale", *DIMENSIONS), default=["levels"])
parser.add_argument("--ablations", action="store_true", help="Add single-dimension, leave-one-dimension-out and abundance/scale-plus-one assessors; saves no fitted models")
parser.add_argument("--assessors", nargs="+", choices=("per-detector", "shared"), default=["per-detector"],
                    help="Rubric assessors to fit: per-detector, a separate fit for each detector (default); "
                         "shared, one model for all detectors, each keeping its own mean. Listing both compares them")
parser.add_argument("--auc-score", choices=("level", "prediction"), help="Default: level for isotonic runs, prediction for regressors")
parser.add_argument("--annotator", help="Select one annotator from merged annotation tables")
args = parser.parse_args()
if args.partition == "locked_confirmation" and not args.cv:
    parser.error("locked_confirmation requires --cv")

if args.ablations and args.predictor not in REGRESSORS:
    parser.error("--ablations requires --predictor ridge, rf or gb")
if "shared" in args.assessors and args.predictor not in ("ridge", "gb"):
    parser.error("--assessors shared requires --predictor ridge or gb")

auc_score = args.auc_score or ("prediction" if args.predictor in REGRESSORS else "level")
if args.predictor in REGRESSORS and auc_score == "level":
    parser.error(f"{args.predictor} comparisons require --auc-score prediction")
metric = "detection_quality"
numeric = [v for v in args.versions if v.isdigit()]
# The results folder already names the first rubric version, so the run name is the predictor (e.g. gb), led by any other
# rubric versions compared, or by the baselines when there is no rubric. Suffixes mark non-default runs.
leading = [f"v{v}".replace(":", "-") for v in args.versions if v.split(":")[0].isdigit() and v != numeric[0]] if numeric else args.versions
run_name = "_".join([*leading, args.predictor])
if args.features != ["levels"]:
    run_name += "_" + "_".join(args.features)
if args.ablations:
    run_name += "_ablations"
if "shared" in args.assessors:
    run_name += "_shared"
if args.prompt_strategy != "zeroshot":
    run_name += f"_{args.prompt_strategy}"
if args.cv:
    run_name += "_cv"
root = results_dir(numeric[0], args.partition, args.prompt_strategy) if numeric else REPO_ROOT / "outputs/results/baselines" / args.partition
output_dir = root / "predictive_power" / run_name
output_dir = annotator_figure_dir(output_dir, args.annotator)
output_dir.mkdir(parents=True, exist_ok=True)
config = split_config_for_version(numeric[0]) if numeric else load_split_config()
images = load_manifest(args.partition, split_config=config)
if args.partition == "calibration":
    images["cohort"] = np.where(images["selection_group"].eq("random"), "random", "properties")
else:
    images["cohort"] = "random"

candidates, coverage, cached_features = {}, [], {}
for entry in args.versions:
    version, _, requested = entry.partition(":")
    if version.isdigit():
        version, requested = entry, ""
    if version == "ionescu":
        if args.predictor not in ("ridge", "gb") or requested not in ("", "predicted_score"):
            parser.error("ionescu requires --predictor ridge or gb and uses predicted_score")
        with np.load(baselines_dir(args.partition) / "ionescu_features.npz") as cached:
            annotations = pd.DataFrame({key: cached[key] for key in ("dataset", "image_id")})
            cached_features[version] = pd.DataFrame(cached["features"], index=pd.MultiIndex.from_frame(annotations))
        # The scalar is generated inside each training fold, never read from ionescu.csv.
        annotations["predicted_score"] = 0.
    elif version in EMBEDDINGS:
        if args.predictor not in ("ridge", "gb") or requested not in ("", "embedding"):
            parser.error(f"{version} requires --predictor ridge or gb and uses the full feature vector")
        with np.load(baselines_dir(args.partition) / f"{version}_features.npz") as cached:
            annotations = pd.DataFrame({key: cached[key] for key in ("dataset", "image_id")})
            cached_features[version] = pd.DataFrame(cached["features"], index=pd.MultiIndex.from_frame(annotations))
        # Placeholder column; the design matrix is swapped in for the real features below.
        annotations["embedding"] = 0.
    else:
        annotations = pd.read_csv(level_path(version, args.partition, args.prompt_strategy), dtype={"image_id": str})
    if args.annotator and "annotator" in annotations:
        annotations = annotations[annotations["annotator"].eq(args.annotator)]
    assert not annotations.duplicated(["dataset", "image_id"]).any(), "Select one annotation per image with --annotator"
    scalar = "level" in annotations
    baseline = not version.split(":")[0].isdigit()
    dimensions = DEFAULT_DIMENSIONS if baseline else rubric_dimensions(version)
    selections = ["level"] if scalar else list(dict.fromkeys(args.features))
    if version == "mllm_count":
        if requested not in ("", "log_count"):
            parser.error("mllm_count uses only log_count")
        selections = ["log_count"]
    elif baseline:
        # Default to every numeric feature the baseline wrote; name:feature picks a subset.
        available = [c for c in annotations.columns if c not in ("dataset", "image_id", "partition", "annotator")
                     and pd.api.types.is_numeric_dtype(pd.to_numeric(annotations[c], errors="coerce"))]
        selections = [requested] if requested else [",".join(available)]
    if args.ablations and not scalar and not baseline:
        selections = list(dict.fromkeys([*selections, "levels", *dimensions, "abundance-and-scale",
                                        *[f"without-{name}" for name in dimensions],
                                        *[f"abundance-and-scale-plus-{name}" for name in dimensions[2:]]]))
    if not scalar and not baseline:
        # Every rubric feature set is fitted with each requested assessor. Shared ones come first, so paired
        # comparisons read per-detector minus shared.
        selections = ([f"{s}-shared" for s in selections] if "shared" in args.assessors else []) + (selections if "per-detector" in args.assessors else [])
    selected = []
    for selection in selections:
        shared = selection.endswith("-shared")
        selection = selection.removesuffix("-shared")
        if baseline:
            columns, kind = selection.split(","), args.predictor
        elif scalar:
            columns, kind = ["level"], "gb" if args.predictor == "gb" else "isotonic"
        elif selection in dimensions:
            columns, kind = [f"{selection}_level"], args.predictor
        else:
            columns = [f"{name}_level" for name in dimensions]
            if selection.startswith("without-"):
                columns.remove(f"{selection.removeprefix('without-')}_level")
            elif selection.startswith("abundance-and-scale-plus-"):
                columns = columns[:2] + [f"{selection.removeprefix('abundance-and-scale-plus-')}_level"]
            elif selection == "abundance-and-scale":
                columns = columns[:2]
            elif selection == "levels-and-fractions":
                columns += [f"{name}_severe_fraction" for name in dimensions[1:] if f"{name}_severe_fraction" in annotations]
            kind = args.predictor
            if kind not in REGRESSORS:
                parser.error("Multiple dimensions require --predictor ridge, rf or gb. Select one dimension for isotonic")
        name = version if (scalar or baseline) else f"{version}:{selection}" + ("-shared" if shared else "")
        candidates[name] = dict(version=version, columns=columns, predictor=kind, shared=shared,
                                inputs=[version if scalar else f"{version}:{column}" for column in columns])
        if baseline:
            candidates[name]["inputs"] = [f"{version}:{column}" for column in columns]
        selected.extend(columns)
    selected = list(dict.fromkeys(selected))
    annotations[selected] = annotations[selected].apply(pd.to_numeric, errors="coerce")
    valid = pd.Series(True, index=annotations.index)
    for column in selected:
        if column.endswith("_fraction"):
            valid &= annotations[column].between(0, 1)
        elif column == "level" or column.endswith("_level"):
            valid &= annotations[column].isin(range(1, 6))
        else:
            valid &= np.isfinite(annotations[column])
    coverage.append(dict(version=version, n_manifest=len(load_manifest(args.partition, split_config=config)),
                         n_annotations=len(annotations), n_valid=int(valid.sum()), n_excluded=int((~valid).sum())))
    print(f"{version}: {valid.sum()} usable / {len(annotations)} annotations")
    annotations = annotations.loc[valid, ["dataset", "image_id", *selected]]
    annotations = annotations.rename(columns={column: version if (scalar and not baseline) else f"{version}:{column}" for column in selected})
    images = images.merge(annotations, on=["dataset", "image_id"], validate="one_to_one")

images = images.sort_values(["dataset", "image_id"]).reset_index(drop=True)
print(f"Shared images: {len(images)}; cohorts: {images['cohort'].value_counts().to_dict()}")
evaluation = pd.read_csv(object_detection_root(args.partition) / "detection_difficulty.csv", dtype={"image_id": str})
scores = evaluation.pivot(index=["dataset", "image_id"], columns="model", values=metric)
scores = scores.loc[pd.MultiIndex.from_frame(images[["dataset", "image_id"]])]
assert scores.notna().all().all(), "Every shared image must have a score for every detector"
models = scores.columns
y = scores.to_numpy()
random_ids = np.flatnonzero(images["cohort"].eq("random"))
# Each image's fold follows its id, not its position in the list, so runs covering slightly
# different images still hold out the same images and stay comparable across invocations.
fold_of = images.loc[random_ids, "image_id"].map(
    lambda image_id: int(hashlib.sha256(f"{config['seed']}:{image_id}".encode()).hexdigest(), 16) % 5).to_numpy()
folds = [(random_ids[fold_of != fold], random_ids[fold_of == fold]) for fold in range(5)]
print(f"Cross-validation seed {config['seed']}, test images per fold {np.bincount(fold_of, minlength=5).tolist()}")

rng = np.random.default_rng(config["seed"])
cohorts = {name: np.flatnonzero(images["cohort"].eq(name)) for name in images["cohort"].unique()}
resamples = {name: rng.integers(len(ids), size=(args.bootstrap, len(ids))) for name, ids in cohorts.items()}
summary, per_model, failures_table = [], [], []
predictions, estimates, bootstraps = {}, {}, {}
assessors, gb_assessors = {}, {}

for version, candidate in candidates.items():
    x = images[candidate["inputs"]].to_numpy(dtype=float)
    is_ridge = candidate["predictor"] == "ridge"
    is_forest = candidate["predictor"] == "rf"
    is_gb = candidate["predictor"] == "gb"
    is_regression = candidate["predictor"] in REGRESSORS
    is_ionescu = version == "ionescu"
    is_embedding = version in EMBEDDINGS
    if is_embedding:
        x = cached_features[version].loc[pd.MultiIndex.from_frame(images[["dataset", "image_id"]])].to_numpy(dtype=float)
    if is_ionescu:
        features = cached_features[version].loc[pd.MultiIndex.from_frame(images[["dataset", "image_id"]])].to_numpy(dtype=float)
    levels = np.full(len(images), np.nan) if is_regression else x[:, 0].astype(int)
    fit, fit_boosting, boosting_predict = (fit_shared_ridge, fit_shared_gb, shared_gb_predict) if candidate["shared"] else (fit_ridge, fit_gb, gb_predict)
    baseline_mean = y[random_ids].mean(axis=0)
    if is_ionescu:
        if is_gb:
            stage1, training = first_stage(features[random_ids], y[random_ids], config["seed"])
        else:
            stage1, coefficients, intercepts, alphas = fit_ionescu(features[random_ids], y[random_ids], config["seed"])
        stage1_coef, stage1_intercept, stage1_alpha = stage1.coef_, stage1.intercept_, stage1.alpha_
        x = (features @ stage1_coef + stage1_intercept)[:, None]
    elif is_forest:
        forests = fit_forest(x[random_ids], y[random_ids], config["seed"])
    elif is_ridge:
        coefficients, intercepts, alphas = fit(x[random_ids], y[random_ids], config["seed"])
    elif not is_gb:
        mapping = fit_mapping(levels[random_ids], y[random_ids])
    # The fit on all random images predicts every image; the held-out folds replace the random cohort below.
    if is_gb:
        gb_models = fit_boosting(training if is_ionescu else x[random_ids], y[random_ids], config["seed"])
        predicted = boosting_predict(gb_models, x)
    elif is_forest:
        predicted = forest_predict(forests, x)
    else:
        predicted = np.clip(x @ coefficients + intercepts, 0, 1) if is_ridge else mapping[levels - 1].copy()
    baseline = np.broadcast_to(baseline_mean, y.shape).copy()
    fold_ids = np.full(len(images), -1)
    fitted = []
    if is_ridge:
        fitted.append(dict(coefficients=coefficients, intercepts=intercepts, alphas=alphas, means=baseline_mean))
        if is_ionescu:
            fitted[0].update(stage1_coefficients=stage1_coef, stage1_intercept=stage1_intercept, stage1_alpha=stage1_alpha)
    elif is_gb:
        fitted.append(dict(models=gb_models, means=baseline_mean) | (dict(stage1=stage1) if is_ionescu else {}))
    for fold, (train, test) in enumerate(folds):
        if is_gb:
            if is_ionescu:
                stage1, training = first_stage(features[train], y[train], config["seed"])
                x[test, 0] = stage1.predict(features[test])
            else:
                training = x[train]
            fold_models = fit_boosting(training, y[train], config["seed"])
            predicted[test] = boosting_predict(fold_models, x[test])
            fitted.append(dict(models=fold_models, means=y[train].mean(axis=0)) | (dict(stage1=stage1) if is_ionescu else {}))
            print(f"{version}: fitted {'a shared GB assessor' if candidate['shared'] else f'{len(models)} GB assessors'} for fold {fold + 1}/{len(folds)}", flush=True)
        elif is_forest:
            predicted[test] = forest_predict(fit_forest(x[train], y[train], config["seed"]), x[test])
            print(f"rf: fitted {len(models)} forests for fold {fold + 1}/{len(folds)}", flush=True)
        elif is_ridge:
            if is_ionescu:
                stage1, coef, intercept, alpha = fit_ionescu(features[train], y[train], config["seed"])
                x[test, 0] = stage1.predict(features[test])
                print(f"ionescu: fitted both stages for fold {fold + 1}/{len(folds)}", flush=True)
            else:
                coef, intercept, alpha = fit(x[train], y[train], config["seed"])
            predicted[test] = np.clip(x[test] @ coef + intercept, 0, 1)
            fitted.append(dict(coefficients=coef, intercepts=intercept, alphas=alpha, means=y[train].mean(axis=0)))
            if is_ionescu:
                fitted[-1].update(stage1_coefficients=stage1.coef_, stage1_intercept=stage1.intercept_, stage1_alpha=stage1.alpha_)
        else:
            predicted[test] = fit_mapping(levels[train], y[train])[levels[test] - 1]
        baseline[test] = y[train].mean(axis=0)
        fold_ids[test] = fold
    if is_ridge:
        for key in fitted[0]:
            assessors[f"{version}/{key}"] = np.stack([entry[key] for entry in fitted])
        assessors[f"{version}/features"] = np.array(candidate["columns"], dtype=str)
    elif is_gb:
        gb_assessors[version] = dict(features=candidate["columns"], fits=fitted)
    predictions[version] = predicted

    for cohort, ids in cohorts.items():
        sample = resamples[cohort]
        level = levels[ids]
        observed, prediction, reference = y[ids], predicted[ids], baseline[ids]
        errors = (observed - prediction) ** 2
        baseline_errors = (observed - reference) ** 2
        mse, baseline_mse = errors.mean(axis=1), baseline_errors.mean(axis=1)
        boot_mse, boot_baseline = mse[sample].mean(axis=1), baseline_mse[sample].mean(axis=1)
        values = dict(rmse=np.sqrt(mse.mean()), mse_skill=skill(mse.mean(), baseline_mse.mean()).item())
        boots = dict(rmse=np.sqrt(boot_mse), mse_skill=skill(boot_mse, boot_baseline))
        row = dict(version=version, predictor=candidate["predictor"], auc_score=auc_score, cohort=cohort, n_images=len(ids), n_models=len(models),
                   baseline_rmse=np.sqrt(baseline_mse.mean()), mae=np.abs(observed - prediction).mean())
        for m, model in enumerate(models):
            per_model.append(dict(version=version, cohort=cohort, model=model, n_images=len(ids),
                                  rmse=np.sqrt(errors[:, m].mean()), baseline_rmse=np.sqrt(baseline_errors[:, m].mean()),
                                  mse_skill=skill(errors[:, m].mean(), baseline_errors[:, m].mean()).item(),
                                  mae=np.abs(observed[:, m] - prediction[:, m]).mean()))
        for threshold in args.failure_thresholds:
            aucs, auc_boot = [], []
            for m, model in enumerate(models):
                failed = observed[:, m] < threshold
                risk = -prediction[:, m] if auc_score == "prediction" else level
                calculate_auc = risk_auc if auc_score == "prediction" else auc
                value = calculate_auc(risk, failed).item()
                boot = calculate_auc(risk[sample], failed[sample])
                low, high = interval(boot)
                failures_table.append(dict(version=version, cohort=cohort, model=model, threshold=threshold, auc_score=auc_score,
                                           n_images=len(ids), n_failures=failed.sum(), prevalence=failed.mean(),
                                           auroc=value, ci_low=low, ci_high=high))
                if np.isfinite(value):
                    aucs.append(value)
                    auc_boot.append(boot)
            key = f"auroc_{threshold:g}"
            values[key] = np.mean(aucs) if aucs else np.nan
            boots[key] = np.mean(auc_boot, axis=0) if aucs else np.full(args.bootstrap, np.nan)
            row[f"{key}_n_models"] = len(aucs)
        for key, value in values.items():
            low, high = interval(boots[key])
            row.update({key: value, f"{key}_ci_low": low, f"{key}_ci_high": high})
            estimates[version, cohort, key] = value
            bootstraps[version, cohort, key] = boots[key]
        summary.append(row)
        print(f"{version} / {cohort}: RMSE {values['rmse']:.4f}, MSE skill {values['mse_skill']:.3f}")

comparisons = []
for first, second in combinations(candidates, 2):
    for cohort in cohorts:
        for key in ["rmse", "mse_skill"] + [f"auroc_{t:g}" for t in args.failure_thresholds]:
            difference = estimates[second, cohort, key] - estimates[first, cohort, key]
            boot = bootstraps[second, cohort, key] - bootstraps[first, cohort, key]
            low, high = interval(boot)
            comparisons.append(dict(version_a=first, version_b=second, cohort=cohort, metric=key,
                                    difference_b_minus_a=difference, ci_low=low, ci_high=high,
                                    n_valid_bootstrap=np.isfinite(boot).sum()))

summary = pd.DataFrame(summary)
for name, table in [("summary", summary), ("per_model", pd.DataFrame(per_model)),
                    ("failure_detection", pd.DataFrame(failures_table)),
                    ("comparisons", pd.DataFrame(comparisons, columns=["version_a", "version_b", "cohort", "metric",
                                                                      "difference_b_minus_a", "ci_low", "ci_high", "n_valid_bootstrap"])),
                    ("coverage", pd.DataFrame(coverage).assign(n_shared=len(images)))]:
    table.to_csv(output_dir / f"{name}.csv", index=False)
# One row per image and detector with one prediction column per method. Score, training-fold baseline and fold are
# the same for every method, so they are stored once.
rows = np.repeat(np.arange(len(images)), len(models))
table = images.loc[rows, ["dataset", "image_id", "cohort"]].reset_index(drop=True).assign(
    model=np.tile(models, len(images)), fold=fold_ids[rows], score=y.ravel(), baseline=baseline.ravel(),
    **{name: predicted.ravel() for name, predicted in predictions.items()})
table.round(6).to_csv(output_dir / "predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
if assessors and not args.ablations:
    # Fitted ridge assessors for frozen transfer. Per method, index 0 is the fit on all images and index k + 1 the
    # fit without outer fold k; coefficients are in the units of the raw features (embeddings: the cached vectors).
    np.savez(output_dir / "assessors.npz", models=np.array(models, dtype=str), **assessors)
if gb_assessors and not args.ablations:
    # Fitted GB assessors, ignored by git. Per method, fits[0] is the fit on all images and fits[k + 1] the fit without
    # outer fold k, each with one model per detector in the order of models (Ionescu also keeps its first stage).
    dump(dict(models=list(models), **gb_assessors), output_dir / "assessors.joblib")

print(f"Saved evaluation to {output_dir}")
print("Intervals use paired image bootstraps conditional on the fitted predictions; calibration results are developmental.")
