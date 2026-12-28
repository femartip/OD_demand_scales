import pandas as pd
import numpy as np
import json
import os
import argparse
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.experiment import (PARTITIONS, load_experiment_config, load_manifest, object_detection_root, split_config_for_version,)


def get_evaluations(folder):
    # Prefer detection-only results when both formats exist for a model.
    paths = {}
    for suffix in ("_detection_and_localization_evaluation.json", "_detection_evaluation.json"):
        for path in folder.rglob(f"*{suffix}"):
            paths[path.name.removesuffix(suffix)] = path
    return paths


parser = argparse.ArgumentParser()
parser.add_argument("--version",type=int,required=True,help="Experiment version")
parser.add_argument("--partition",required=True,choices=PARTITIONS,help="Experimental partition to aggregate")
args = parser.parse_args()

output_root = object_detection_root(args.partition)
experiment_config = load_experiment_config(args.version)
datasets = load_manifest(args.partition, split_config=split_config_for_version(args.version))["dataset"].unique().tolist()
all_paths = {}
for dataset in datasets:
    print(dataset)
    folder = output_root / dataset
    all_paths[dataset] = get_evaluations(folder)

print(all_paths)

df = pd.DataFrame()
for dataset in all_paths:
    expected_image_ids = set(load_manifest(args.partition, dataset, split_config_for_version(args.version))["image_id"])
    for model, file_path in all_paths[dataset].items():
        with open(file_path, 'r') as file:
            data = json.load(file)
            temp_df = pd.DataFrame()
            for i,image in enumerate(data['samples']):
                image_name_with_extension = os.path.basename(image['filepath'])
                temp_df.loc[i, "image_id"] = os.path.splitext(image_name_with_extension)[0]
                # Crowd regions are ignored, as in the COCO protocol: predictions matched to them are
                # neither true nor false positives, and unmatched crowd regions are not misses.
                ground_truth = (image.get('ground_truth') or {}).get('detections', [])
                crowd = {g['_id'] for g in ground_truth if g.get('iscrowd')}
                predictions = (image.get('predictions') or {}).get('detections', [])
                matched = [p for p in predictions if p.get('mapped_detection') == 'tp' and p.get('mapped_detection_id') not in crowd]
                temp_df.loc[i, "tp"] = len(matched)
                temp_df.loc[i, "fp"] = image['eval_coco_fp']
                temp_df.loc[i, "fn"] = image['eval_coco_fn'] - sum(g.get('mapped_detection') == 'fn' for g in ground_truth if g['_id'] in crowd)

                # Sum the IoU of the matched predictions, so a true positive can be
                # credited by how well its box fits instead of merely counted.
                temp_df.loc[i, "iou_sum"] = sum(p['mapped_detection_iou'] for p in matched)

            actual_image_ids = set(temp_df["image_id"].astype(str))
            if actual_image_ids != expected_image_ids or len(temp_df) != len(expected_image_ids):
                raise ValueError(f"{file_path} does not exactly match the {args.partition} manifest for {dataset}")
                
            temp_df["model"] = model
            temp_df["dataset"] = dataset
            temp_df["partition"] = args.partition
            df = pd.concat([df, temp_df])

if df.empty:
    raise RuntimeError(f"No evaluation files found under {output_root}")

duplicate_key = ["dataset", "image_id", "model"]
if df.duplicated(duplicate_key).any():
    raise ValueError(f"Duplicate evaluation rows found for {duplicate_key}")

df["detection_match_rate"] = df["tp"] / (df["tp"] + df["fn"] + df["fp"])

df = df.fillna(float(experiment_config["evaluation"]["empty_union_score"]))

# Quality scores credit each true positive by its IoU instead of counting it, so
# detection_quality = detection_match_rate * (mean IoU of matched objects). That mean
# IoU is not stored because it is exactly detection_quality / detection_match_rate.
empty_union_score = float(experiment_config["evaluation"]["empty_union_score"])
union = df["tp"] + df["fn"] + df["fp"]
df["detection_quality"] = np.where(union > 0, df["iou_sum"] / union, empty_union_score)


os.makedirs(output_root, exist_ok=True)
output_path = output_root / "detection_difficulty.csv"
df.to_csv(output_path, index = False)
print(f"Merged all object detection results to {output_path}")
