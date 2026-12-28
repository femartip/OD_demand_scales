import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import load

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.assessor import interval, risk_auc, skill
from common.experiment import (EXTERNAL_PARTITIONS, PROMPT_STRATEGIES, annotations_dir, annotator_figure_dir, baselines_dir, load_manifest,
                               object_detection_root, results_dir, split_config_for_version)

EMBEDDINGS = ("resnet50", "dinov2")
REGIMES = ("frozen", "recalibrated")
breakdowns = {"coco-o": ["domain"], "coco-c": ["corruption", "severity"], "bdd100k": []}

parser = argparse.ArgumentParser(description="Apply the assessors fitted on locked_confirmation to an external set, frozen and with a per-detector shift")
parser.add_argument("versions", nargs="+", help="Rubric versions and/or baseline names, as given to the locked evaluate_rubrics.py --cv run")
parser.add_argument("prompt_strategy", choices=PROMPT_STRATEGIES)
parser.add_argument("--partition", required=True, choices=EXTERNAL_PARTITIONS)
parser.add_argument("--annotator", help="Annotator selected in the evaluator run")
parser.add_argument("--predictor", choices=("ridge", "gb"), default="gb", help="Predictor of the locked evaluator run")
parser.add_argument("--failure-thresholds", nargs="+", type=float, default=[0.25, 0.5, 0.75])
parser.add_argument("--bootstrap", type=int, default=1000)
args = parser.parse_args()

# Models saved by evaluate_rubrics.py VERSIONS PROMPT --partition locked_confirmation --cv --predictor PREDICTOR [--annotator NAME],
# whose folder name is rebuilt here the same way. Only the given methods are transferred.
version = next(v for v in args.versions if v.isdigit())
leading = [f"v{v}".replace(":", "-") for v in args.versions if v.split(":")[0].isdigit() and v != version]
run_name = "_".join([*leading, args.predictor]) + ("" if args.prompt_strategy == "zeroshot" else f"_{args.prompt_strategy}")
source_dir = annotator_figure_dir(results_dir(version, "locked_confirmation", args.prompt_strategy) / "predictive_power" / f"{run_name}_cv", args.annotator)
if args.predictor == "gb":
    saved = load(source_dir / "assessors.joblib")
else:
    # The ridge archive stacks each field over the fits under "method/field"; regroup it like the GB file.
    with np.load(source_dir / "assessors.npz") as archive:
        saved, grouped = {"models": list(archive["models"])}, {}
        for key in archive.files:
            if "/" in key:
                method, field = key.split("/")
                grouped.setdefault(method, {})[field] = archive[key]
    for method, fields in grouped.items():
        features = list(fields.pop("features"))
        saved[method] = dict(features=features, fits=[{field: values[k] for field, values in fields.items()} for k in range(len(fields["means"]))])
models = list(saved["models"])
methods = [f"{v}:levels" if v.isdigit() else v for v in args.versions]
assert all(method in saved for method in methods), f"{source_dir} has assessors for {[key for key in saved if key != 'models']}"
config = split_config_for_version(version)
output_dir = annotator_figure_dir(results_dir(version, args.partition, args.prompt_strategy) / "transfer" / run_name, args.annotator)
output_dir.mkdir(parents=True, exist_ok=True)


def load_inputs(method, partition):
    # Each method's inputs for the usable images of a partition, indexed by image_id, in the order the assessor was fitted on.
    if method in EMBEDDINGS or method == "ionescu":
        with np.load(baselines_dir(partition) / f"{method}_features.npz") as cached:
            inputs = pd.DataFrame(cached["features"], index=cached["image_id"].astype(str))
    else:
        name = method.split(":")[0]
        path = (annotations_dir(name, partition) / f"v{name}_detection_{args.prompt_strategy}_dataset_gpt_difficulty.csv" if name.isdigit()
                else baselines_dir(partition) / f"{method}.csv")
        table = pd.read_csv(path, dtype={"image_id": str})
        if args.annotator and "annotator" in table:
            table = table[table["annotator"].eq(args.annotator)]
        inputs = table.set_index("image_id")[list(saved[method]["features"])].apply(pd.to_numeric, errors="coerce")
        inputs = inputs[inputs.filter(like="_level").isin(range(1, 6)).all(axis=1)]
    assert inputs.index.is_unique, f"Select one {method} annotation per image with --annotator"
    return inputs[np.isfinite(inputs).all(axis=1)]


def usable(rows, partition):
    # The images every method can predict, with their detector scores and each method's inputs in the same order.
    inputs = {method: load_inputs(method, partition) for method in methods}
    rows = rows[np.logical_and.reduce([rows["image_id"].isin(table.index) for table in inputs.values()])].reset_index(drop=True)
    evaluation = pd.read_csv(object_detection_root(partition) / "detection_difficulty.csv", dtype={"image_id": str})
    scores = evaluation.pivot(index="image_id", columns="model", values="detection_quality")[models].reindex(rows["image_id"])
    assert scores.notna().all().all(), f"Every usable {partition} image must have a score for every detector"
    return rows, scores.to_numpy(), {method: table.loc[rows["image_id"]] for method, table in inputs.items()}


def predict(method, inputs, fit):
    # Unclipped predictions of one saved locked fit (index 0: all images; k + 1: without outer fold k).
    entry = saved[method]["fits"][fit]
    x = inputs.to_numpy(dtype=float)
    if args.predictor == "gb":
        if method == "ionescu":
            x = entry["stage1"].predict(x)[:, None]
        return np.column_stack([model.predict(x) for model in entry["models"]])
    if method == "ionescu":
        x = (x @ entry["stage1_coefficients"] + entry["stage1_intercept"])[:, None]
    return x @ entry["coefficients"] + entry["intercepts"]


def held_out(method, inputs, split_of):
    # Unclipped frozen predictions for rows held out in split split_of, with that split's shift, target mean and COCO detector means.
    raw, offset, target_mean, coco_mean = (np.zeros((len(split_of), len(models))) for _ in range(4))
    for k, (_, fit) in enumerate(splits):
        rows = split_of == k
        raw[rows] = predict(method, inputs[rows], fit)
        offset[rows], target_mean[rows] = shifts[method, k]
        coco_mean[rows] = saved[method]["fits"][fit]["means"]
    return raw, offset, target_mean, coco_mean


manifest = load_manifest(args.partition, split_config=config)
split_column = "role" if args.partition == "bdd100k" else "fold"
rows, y_all, inputs = usable(manifest[["dataset", "image_id", "source_group_id", *breakdowns[args.partition], split_column]], args.partition)
# Each split holds out target images, estimates the shift on other labelled target images and starts from one locked fit: BDD100K uses its
# adaptation images for its test images; COCO-O and COCO-C hold out each target fold in turn. A COCO-C fold k starts from the fit without
# outer fold k, which never saw its clean sources; the other sets start from the fit on all locked images.
if args.partition == "bdd100k":
    split_of = np.where(rows["role"].eq("test"), 0, -1)
    splits = [(rows["role"].eq("adaptation").to_numpy(), 0)]
else:
    split_of = rows["fold"].astype(int).to_numpy()
    splits = [(split_of != k, k + 1 if args.partition == "coco-c" else 0) for k in range(5)]
# Recalibration adds one shift per method and detector, the mean residual of the unclipped frozen prediction, keeping every slope fixed.
shifts = {(method, k): ((y_all[adaptation] - predict(method, inputs[method][adaptation], fit)).mean(axis=0), y_all[adaptation].mean(axis=0))
          for method in methods for k, (adaptation, fit) in enumerate(splits)}

test = split_of >= 0
images, y = rows[test].reset_index(drop=True), y_all[test]
fits = np.array([fit for _, fit in splits])[split_of[test]]
print(f"{args.partition}: {len(images)} test images usable by every method, {images['source_group_id'].nunique()} source groups; "
      f"shifts from {', '.join(str(adaptation.sum()) for adaptation, _ in splits)} target images per split")
predictions, means, coco_errors, target_errors, table = {}, {}, {}, {}, []
for method in methods:
    raw, offset, target_mean, coco_mean = held_out(method, inputs[method][test], split_of[test])
    predictions[method, "frozen"], predictions[method, "recalibrated"] = np.clip(raw, 0, 1), np.clip(raw + offset, 0, 1)
    means[method] = (coco_mean, target_mean)
    coco_errors[method], target_errors[method] = ((y - coco_mean) ** 2).mean(axis=1), ((y - target_mean) ** 2).mean(axis=1)
    for m, model in enumerate(models):
        table.append(images.assign(cohort="test", fit=fits, method=method, model=model, score=y[:, m], raw_prediction=raw[:, m],
                                   prediction=predictions[method, "frozen"][:, m], offset=offset[:, m],
                                   recalibrated_prediction=predictions[method, "recalibrated"][:, m], baseline=coco_mean[:, m], target_mean=target_mean[:, m]))
if args.partition == "coco-c":
    # The clean sources come from locked_confirmation and take their fold's fit and shift, for paired change analyses.
    sources = images.drop_duplicates("source_group_id").assign(dataset="coco-rem", image_id=lambda frame: frame["source_group_id"], corruption="clean", severity=0)
    sources, y_clean, clean_inputs = usable(sources, "locked_confirmation")
    print(f"clean sources usable by every method: {len(sources)}")
    for method in methods:
        raw, offset, target_mean, coco_mean = held_out(method, clean_inputs[method], sources["fold"].astype(int).to_numpy())
        for m, model in enumerate(models):
            table.append(sources.assign(cohort="clean", fit=sources["fold"].astype(int) + 1, method=method, model=model, score=y_clean[:, m],
                                        raw_prediction=raw[:, m], prediction=np.clip(raw[:, m], 0, 1), offset=offset[:, m],
                                        recalibrated_prediction=np.clip(raw[:, m] + offset[:, m], 0, 1), baseline=coco_mean[:, m], target_mean=target_mean[:, m]))

candidates = [(method, regime) for method in methods for regime in REGIMES]
errors = {candidate: ((y - predictions[candidate]) ** 2).mean(axis=1) for candidate in candidates}
signed = {candidate: (predictions[candidate] - y).mean(axis=1) for candidate in candidates}


def metrics(candidate, ids, auroc=True):
    # Skill against the frozen COCO detector means and against the mean of the target images used for the shift.
    error = errors[candidate][ids].mean()
    values = dict(rmse=np.sqrt(error), mse_skill=float(skill(error, coco_errors[candidate[0]][ids].mean())),
                  mse_skill_target=float(skill(error, target_errors[candidate[0]][ids].mean())), bias=signed[candidate][ids].mean(),
                  mae=np.abs(predictions[candidate][ids] - y[ids]).mean())
    for threshold in args.failure_thresholds if auroc else []:
        values[f"auroc_{threshold:g}"] = np.nanmean(risk_auc(-predictions[candidate][ids].T, (y[ids] < threshold).T))
    return values


# Resample source groups, not images, with the same draws for every method and regime so differences are paired.
# Intervals are conditional on the fitted models and shifts.
rng = np.random.default_rng(config["seed"])
members = list(images.groupby("source_group_id").indices.values())
draws = [np.concatenate([members[g] for g in rng.integers(len(members), size=len(members))]) for _ in range(args.bootstrap)]
everything = np.arange(len(images))
estimates = {candidate: metrics(candidate, everything) for candidate in candidates}
boots = {candidate: pd.DataFrame([metrics(candidate, ids) for ids in draws]) for candidate in candidates}

summary, comparisons, breakdown, per_model = [], [], [], []
for method, regime in candidates:
    candidate = (method, regime)
    row = dict(method=method, regime=regime, n_images=len(images), n_groups=len(members), n_models=len(models),
               baseline_rmse=np.sqrt(coco_errors[method].mean()), target_rmse=np.sqrt(target_errors[method].mean()))
    for key, value in estimates[candidate].items():
        low, high = interval(boots[candidate][key].to_numpy())
        row.update({key: value, f"{key}_ci_low": low, f"{key}_ci_high": high})
    summary.append(row)
    print(f"{method} / {regime}: MSE skill {row['mse_skill']:.3f} [{row['mse_skill_ci_low']:.3f}, {row['mse_skill_ci_high']:.3f}], "
          f"over target mean {row['mse_skill_target']:.3f}, RMSE {row['rmse']:.4f}, bias {row['bias']:+.4f}")
    prediction, (coco_mean, target_mean) = predictions[candidate], means[method]
    for m, model in enumerate(models):
        error = ((y[:, m] - prediction[:, m]) ** 2).mean()
        per_model.append(dict(method=method, regime=regime, model=model, rmse=np.sqrt(error), bias=(prediction[:, m] - y[:, m]).mean(),
                              mae=np.abs(prediction[:, m] - y[:, m]).mean(), mse_skill=float(skill(error, ((y[:, m] - coco_mean[:, m]) ** 2).mean())),
                              mse_skill_target=float(skill(error, ((y[:, m] - target_mean[:, m]) ** 2).mean()))))
    for group, ids in images.groupby(breakdowns[args.partition]).indices.items() if breakdowns[args.partition] else []:
        inside = np.zeros(len(images), dtype=bool)
        inside[ids] = True
        group_boots = pd.DataFrame([metrics(candidate, draw[inside[draw]], auroc=False) for draw in draws])
        group_row = dict(method=method, regime=regime, **dict(zip(breakdowns[args.partition], group if isinstance(group, tuple) else (group,))), n_images=len(ids))
        for key, value in metrics(candidate, ids, auroc=False).items():
            low, high = interval(group_boots[key].to_numpy())
            group_row.update({key: value, f"{key}_ci_low": low, f"{key}_ci_high": high})
        breakdown.append(group_row)

# Recalibrated minus frozen for each method, and method against method within each regime.
pairs = [((method, "frozen"), (method, "recalibrated")) for method in methods]
pairs += [((first, regime), (second, regime)) for regime in REGIMES for first, second in combinations(methods, 2)]
for first, second in pairs:
    for key in estimates[first]:
        low, high = interval(boots[second][key].to_numpy() - boots[first][key].to_numpy())
        comparisons.append(dict(method_a=first[0], regime_a=first[1], method_b=second[0], regime_b=second[1], metric=key,
                                difference_b_minus_a=estimates[second][key] - estimates[first][key], ci_low=low, ci_high=high))

for name, frame in [("summary", pd.DataFrame(summary)), ("comparisons", pd.DataFrame(comparisons)), ("per_model", pd.DataFrame(per_model)),
                    ("breakdown", pd.DataFrame(breakdown)), ("predictions", pd.concat(table, ignore_index=True))]:
    if len(frame):
        frame.to_csv(output_dir / (f"{name}.csv.gz" if name == "predictions" else f"{name}.csv"), index=False)
print(f"Saved transfer results to {output_dir}")
