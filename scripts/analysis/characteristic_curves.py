import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import sys
import os
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.assessor import interval
from common.experiment import (MODEL_FAMILIES, PARTITIONS, PROMPT_STRATEGIES, annotations_dir, figures_dir, object_detection_root, load_manifest, results_dir, split_config_for_version, load_experiment_config,)

plt.rcParams.update({"font.size": 13, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 12, "ytick.labelsize": 13, "legend.fontsize": 15})


def plot_dimensions(table, dimensions, annotators, output):
    panels = [("Repeatability (ordinal α)", "alpha_estimate", "alpha_ci_low", "alpha_ci_high"),
              ("Skill using one dimension", "skill_alone", "alone_ci_low", "alone_ci_high"),
              ("Skill gained by including it", "skill_gain", "ci_low", "ci_high")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 7), sharey=True)
    y = np.arange(len(dimensions))
    for ax, (title, estimate, low, high) in zip(axes, panels):
        for i, name in enumerate(annotators):
            data = table.loc[name].loc[dimensions]
            row = y + (i - (len(annotators) - 1) / 2) * 0.75 / len(annotators)
            color = ["#2964a2", "#ac5e0a", "#008477", "#823e91"][i % 4]
            ax.hlines(row, data[low], data[high], color=color, lw=1.6)
            ax.scatter(data[estimate], row, color=color, s=35, label=name)
        ax.set_yticks(y, [name.replace("_", " ").capitalize() for name in dimensions], fontsize=12)
        ax.set_title(title, fontsize=14, pad=12)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
    axes[0].invert_yaxis()
    axes[2].axvline(0, color="grey", lw=1, zorder=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=len(annotators), frameon=False, fontsize=11)
    fig.text(0.5, 0.02, f"95% image bootstrap intervals. Repeatability uses {table.valid_n.iloc[0]:,} images and three runs. "
             f"Skill uses {table.n_images.iloc[0]:,} images and the first run.", ha="center", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.91))
    fig.savefig(output)
    plt.close(fig)


parser = argparse.ArgumentParser()
parser.add_argument("version")
parser.add_argument("prompt_strategy", choices=PROMPT_STRATEGIES)
parser.add_argument("--partition", required=True, choices=PARTITIONS)
parser.add_argument("--columns", nargs="+", default=["level"], help="Annotation columns, or dimensions for all configured levels")
parser.add_argument("--annotator", help="Select one annotator from merged annotations")
parser.add_argument("--image-ids", type=Path, help="CSV of images shared by the annotators")
parser.add_argument("--compare-families", nargs=2, choices=MODEL_FAMILIES, metavar="FAMILY", help="Also overlay two families in the same dimension panels")
args = parser.parse_args()
if args.compare_families and args.columns == ["level"]:
    parser.error("--compare-families requires dimension columns")

version = str(args.version)
prompt_strategy = args.prompt_strategy
strategy_display = "Zero-shot" if prompt_strategy == "zeroshot" else "Few-shot"
figure_dir = figures_dir(version, args.partition, args.annotator)
figure_dir.mkdir(parents=True, exist_ok=True)
annotation_dir = annotations_dir(version, args.partition)
evaluation_dir = object_detection_root(args.partition)


metric = "detection_quality"
display_name = "Object Detection"
color = "#FF6859"

df = pd.read_csv(evaluation_dir / "detection_difficulty.csv", dtype={'image_id': object}, usecols=["dataset", "image_id", "model", metric],)

gpt_diff = pd.read_csv(annotation_dir / f"v{version}_detection_{prompt_strategy}_dataset_gpt_difficulty.csv",dtype={'image_id': object},)


annotators = []
columns = args.columns
if columns == ["dimensions"]:
    experiment = load_experiment_config(version)
    dimensions = list(experiment["rubric"]["prompts_separate"])
    columns = [f"{name}_level" for name in dimensions]
    if not args.annotator:
        annotators = experiment.get(args.partition, {}).get("annotators", [])
if args.annotator:
    gpt_diff = gpt_diff[gpt_diff["annotator"].eq(args.annotator)]
elif annotators:
    root = results_dir(version, args.partition, prompt_strategy)
    prediction_dir = root / "predictive_power"
    args.image_ids = args.image_ids or prediction_dir / "common_images.csv"
    gpt_diff = gpt_diff[gpt_diff["annotator"].isin(annotators)]
if args.image_ids:
    gpt_diff = gpt_diff[gpt_diff["image_id"].isin(pd.read_csv(args.image_ids, dtype=str)["image_id"])]
keys = ["dataset", "image_id", "annotator"] if annotators else ["dataset", "image_id"]
assert not gpt_diff.duplicated(keys).any(), "Select one annotation per image with --annotator"
if columns != ["level"]:
    gpt_diff[columns] = gpt_diff[columns].apply(pd.to_numeric, errors="coerce")
    manifest = load_manifest(args.partition, split_config=split_config_for_version(version))
    manifest["cohort"] = np.where(manifest["selection_group"].eq("random"), "random", "properties") if args.partition == "calibration" else "random"
    gpt_diff = gpt_diff.merge(manifest[["dataset", "image_id", "cohort"]], on=["dataset", "image_id"], validate="many_to_one")
    grouped = df.groupby(["dataset", "image_id"], as_index=False)[metric].mean()
    final = gpt_diff.merge(grouped, on=["dataset", "image_id"], validate="many_to_one")
    final["plot_annotator"] = final["annotator"] if annotators else args.annotator or ""
    layout = (int(np.ceil(len(columns) / 2)), min(2, len(columns)))
    groups = {family: [family] for family in MODEL_FAMILIES}
    if args.compare_families:
        groups["_vs_".join(args.compare_families)] = args.compare_families
    levels = []
    for (annotator, cohort), frame in final.groupby(["plot_annotator", "cohort"]):
        figure_dir = figures_dir(version, args.partition, annotator)
        figure_dir.mkdir(parents=True, exist_ok=True)
        suffix = "_".join(args.columns)
        rng = np.random.default_rng(split_config_for_version(version)["seed"])
        level_tables = {}
        for column in columns:
            data = frame[frame[column].isin(range(1, 6))]
            stats = data.groupby(column)[metric].agg(["mean", "count"]).reindex(range(1, 6)).rename_axis("level").assign(ci_low=np.nan, ci_high=np.nan)
            stats["count"] = stats["count"].fillna(0).astype(int)
            for level, values in data.groupby(column)[metric]:
                boot = values.to_numpy()[rng.integers(len(values), size=(1000, len(values)))].mean(axis=1)
                stats.loc[int(level), ["ci_low", "ci_high"]] = interval(boot)
            level_tables[column] = stats.assign(dimension=column.removesuffix("_level"))
        scores = df.merge(frame[["dataset", "image_id", *columns]], on=["dataset", "image_id"], validate="many_to_one")
        for plot in ("distribution", "performance"):
            fig, axes = plt.subplots(*layout, figsize=(3.6 * layout[1], 2.4 * layout[0]), squeeze=False, layout="constrained")
            for ax, column in zip(axes.flat, columns):
                stats = level_tables[column]
                count = stats["count"]
                if plot == "distribution":
                    ax.bar(range(1, 6), count, color="#31005c")
                else:
                    per_model = scores[scores[column].isin(range(1, 6))].groupby(["model", column])[metric].mean().unstack(column).reindex(columns=range(1, 6))
                    ax.plot(range(1, 6), per_model.T, color="grey", alpha=0.3, linewidth=0.7)
                    ax.errorbar(range(1, 6), stats["mean"], yerr=[stats["mean"] - stats["ci_low"], stats["ci_high"] - stats["mean"]], marker="o", color=color, capsize=3, zorder=3,
                                linewidth=2.2, markersize=7, markeredgecolor="white", elinewidth=1.5)
                    ax.set(ylim=(0, 1), yticks=np.linspace(0, 1, 5))
                ax.set(title=column.removesuffix("_level").replace("_", " ").title(),
                       xlim=(0.6, 5.4), xticks=range(1, 6), xticklabels=[f"{level}\n{'n=' if level == 1 else ''}{count.loc[level]}" for level in range(1, 6)])
                ax.grid(axis="y", alpha=0.15)
            for ax in axes[:, 0]:
                ax.set_ylabel("Mean detection S" if plot == "performance" else "Images")
            for ax in list(axes.flat)[len(columns):]:
                ax.set_visible(False)
            fig.savefig(figure_dir / f"v{version}_detection_{prompt_strategy}_{cohort}_{suffix}_{plot}.pdf")
            fig.savefig(figure_dir / f"v{version}_detection_{prompt_strategy}_{cohort}_{suffix}_{plot}.png", dpi=160)
            plt.close(fig)
        table = pd.concat(level_tables.values())
        table.to_csv(figure_dir / f"v{version}_detection_{prompt_strategy}_{cohort}_{suffix}_levels.csv")
        if annotators:
            levels.append(table.assign(annotator=annotator))
        fractions = [column for column in frame if column.endswith("_severe_fraction")]
        if fractions:
            fig, axes = plt.subplots(2, 3, figsize=(15, 8), squeeze=False)
            for ax, column in zip(axes.flat, fractions):
                data = frame[[column, metric]].dropna()
                ax.scatter(data[column], data[metric], alpha=0.15, s=12, color=color)
                bins = pd.cut(data[column], [0, 0.25, 0.5, 0.75, 1], include_lowest=True)
                trend = data.groupby(bins, observed=True)[[column, metric]].mean()
                ax.plot(trend[column], trend[metric], 'o-', color="#31005c")
                ax.set(xlabel="Fraction at levels 4–5", ylabel="Mean detection S", xlim=(0, 1), ylim=(0, 1),
                       title=column.removesuffix("_severe_fraction").replace("_", " ").title())
            for ax in list(axes.flat)[len(fractions):]:
                ax.set_visible(False)
            fig.suptitle(f"v{version} / {cohort}")
            fig.tight_layout()
            fig.savefig(figure_dir / f"v{version}_detection_{prompt_strategy}_{cohort}_{suffix}_severe_fractions.pdf")
            plt.close(fig)
        for group, families in groups.items():
            family_models = [model for family in families for model in MODEL_FAMILIES[family]]
            data = scores[scores["model"].isin(family_models)]
            if data.empty:
                continue
            ncol = len(families) if len(families) > 1 else 3
            fig, axes = plt.subplots(*layout, figsize=(3.6 * layout[1], 2.4 * layout[0] + 0.35 * np.ceil(len(family_models) / ncol)), squeeze=False, layout="constrained")
            for ax, column in zip(axes.flat, columns):
                valid = data[data[column].isin(range(1, 6))]
                count = valid.drop_duplicates(["dataset", "image_id"])[column].value_counts()
                for index, family in enumerate(families):
                    palette = (plt.cm.Blues, plt.cm.Oranges)[index] if len(families) > 1 else plt.cm.viridis
                    colors = palette(np.linspace(0.4, 0.95, len(MODEL_FAMILIES[family])))
                    for model, model_color in zip(MODEL_FAMILIES[family], colors):
                        samples = valid[valid["model"].eq(model)]
                        if samples.empty:
                            continue
                        trend = samples.groupby(column)[metric].mean().reindex(range(1, 6))
                        label = model.removesuffix("-coco-torch")
                        ax.plot(trend.index, trend, marker=("o", "^")[index], linestyle=("-", "--")[index],
                                markersize=3.5, linewidth=1.3, label=label, color=model_color)
                ax.set(title=column.removesuffix("_level").replace("_", " ").title(), ylim=(0, 1), yticks=np.linspace(0, 1, 5),
                       xlim=(0.6, 5.4), xticks=range(1, 6), xticklabels=[f"{level}\n{'n=' if level == 1 else ''}{count.get(level, 0)}" for level in range(1, 6)])
                ax.grid(axis="y", alpha=0.15)
            for ax in axes[:, 0]:
                ax.set_ylabel("Mean detection S")
            spare = list(axes.flat)[len(columns):]
            for ax in spare:
                ax.set_axis_off()
            handles, labels = axes.flat[0].get_legend_handles_labels()
            if spare:
                spare[0].legend(handles, labels, loc="center", ncol=len(families),
                                title="Model variants", frameon=False, handlelength=2)
            else:
                fig.legend(handles, labels, loc="outside lower center", ncol=ncol, frameon=False)
            stem = f"v{version}_{group}_detection_{prompt_strategy}_{cohort}_{suffix}_accuracy_curves"
            fig.savefig(figure_dir / f"{stem}.pdf")
            fig.savefig(figure_dir / f"{stem}.png", dpi=160)
            plt.close(fig)
    if annotators:
        prediction_dir.mkdir(parents=True, exist_ok=True)
        pd.concat(levels).to_csv(prediction_dir / "levels.csv")
        stability = root / "stability/stability.csv"
        ablations = prediction_dir / "ablations.csv"
        if stability.is_file() and ablations.is_file():
            index = ["annotator", "dimension"]
            comparison = pd.read_csv(stability, index_col=index).join(pd.read_csv(ablations, index_col=index))
            plot_dimensions(comparison, dimensions, annotators, prediction_dir / "dimensions.pdf")
    sys.exit(0)

gpt_diff = gpt_diff[gpt_diff['level'] != 'error']


try:
    gpt_diff["level"] = gpt_diff["level"].apply(lambda x: int(re.search(r'\d+', x).group()))
except TypeError:
    pass

level_counts = gpt_diff["level"].value_counts().sort_index()
print(level_counts)

level_counts.plot(kind='bar', color = "#31005c")

plt.xticks(rotation=0)
plt.xlabel('Level')
plt.ylabel('Count')
plt.title(f'{display_name} Demand-Level Distribution — {strategy_display} ({args.partition})')

plt.savefig(figure_dir / f"v{version}_detection_{prompt_strategy}_level_distribution.pdf")


grouped = df.groupby(['dataset', 'image_id'], as_index=False)[metric].mean()
print(grouped)

final = pd.merge(grouped, gpt_diff, on=['dataset', 'image_id'])
final = final.dropna()
final = final[(final['level'] >= 1) & (final['level'] <= 5)]


print(final)

plt.figure(figsize=(9, 6))

avg_trend = final.groupby('level')[metric].mean().reset_index()

avg_trend['level'] = avg_trend['level'].astype(str)


print(avg_trend)

plt.plot(avg_trend['level'], avg_trend[metric], color=color, linewidth=2, label=f'{display_name} Quality',marker='o')





plt.xlabel(f'{display_name} demand level')
plt.ylabel(f'{display_name} quality')
plt.title(f'Mean {display_name} Quality by Demand Level — {strategy_display} ({args.partition})')
plt.legend()
plt.savefig(figure_dir / f"v{version}_detection_{prompt_strategy}_accuracy_curve.pdf")

plt.show()
