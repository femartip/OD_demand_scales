"""Prepare the external evaluation images, COCO detection labels and split manifests."""
import argparse
from collections import Counter, defaultdict
import hashlib
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
import random
import tomllib
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/datasets"
CONFIG = tomllib.loads((ROOT / "configs/splits.toml").read_text())
SPLITS = ROOT / CONFIG["manifest_dir"]
SEED = CONFIG["seed"]
DOMAINS = {"sketch": 198, "weather": 192, "cartoon": 399, "painting": 191, "tattoo": 184, "handmake": 192}
FAMILIES = ("motion_blur", "defocus_blur", "jpeg", "shot_noise", "brightness", "contrast")


def by_image(data):
    annotations = defaultdict(list)
    for ann in data["annotations"]:
        annotations[ann["image_id"]].append(ann)
    return annotations


def coco_o(categories):
    rng = random.Random(SEED)
    with ZipFile(DATA / "coco-o/source/ood_coco.zip") as archive:
        for domain, count in DOMAINS.items():
            prefix = f"ood_coco/{domain}"
            raw = json.loads(archive.read(f"{prefix}/annotations/instances_val2017.json"))
            assert {c["id"]: c["name"] for c in raw["categories"]} == categories
            annotations = by_image(raw)
            sample = rng.sample(sorted(raw["images"], key=lambda im: im["file_name"]), count)
            groups = defaultdict(list)
            for image in sample:
                # These different tattoo designs use the same underlying photograph.
                group = 33 if domain == "tattoo" and image["id"] in (415, 891) else image["id"]
                groups[group].append(image)
            sizes = [0] * 5
            for group, members in sorted(groups.items(), key=lambda item: -len(item[1])):
                fold = sizes.index(min(sizes))
                sizes[fold] += len(members)
                for image in members:
                    key = f"{domain}_{image['id']:012d}"
                    data = archive.read(f"{prefix}/val2017/{image['file_name']}")
                    row = dict(image_id=key, source_split="validation", source_group_id=f"{domain}_{group:012d}",
                               domain=domain, source_image_id=image["id"], fold=fold)
                    yield row, data, annotations[image["id"]]


def corrupt(image, family, severity, seed):
    # The same parameters as the degradation study. Each variant starts from the clean pixels.
    rng = np.random.default_rng(seed)
    index = severity // 2
    if family == "motion_blur":
        size = (9, 17, 27)[index]
        center = size // 2
        kernel = np.zeros((size, size), np.float32)
        kernel[center, :] = 1
        rotation = cv2.getRotationMatrix2D((center, center), rng.uniform(0, 180), 1)
        kernel = cv2.warpAffine(kernel, rotation, (size, size))
        return cv2.filter2D(image, -1, kernel / kernel.sum())
    if family == "defocus_blur":
        radius, sigma = ((3, 0.1), (6, 0.5), (10, 0.5))[index]
        side = max(8, radius)
        x, y = np.mgrid[-side:side + 1, -side:side + 1]
        disk = (x**2 + y**2 <= radius**2).astype(np.float32)
        kernel = cv2.GaussianBlur(disk, (3, 3), sigma)
        return cv2.filter2D(image, -1, kernel / kernel.sum())
    if family == "jpeg":
        quality = (25, 15, 7)[index]
        encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
        return cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if family == "brightness":
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] + (0.1, 0.3, 0.5)[index] * 255, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    pixels = image.astype(np.float32) / 255
    if family == "shot_noise":
        rate = (60, 12, 3)[index]
        pixels = np.clip(rng.poisson(pixels * rate) / rate, 0, 1).astype(np.float32)
    elif family == "contrast":
        mean = pixels.mean(axis=(0, 1), keepdims=True)
        pixels = np.clip((pixels - mean) * (0.4, 0.2, 0.05)[index] + mean, 0, 1)
    return (pixels * 255).astype(np.uint8)


def coco_c(reference):
    annotations = by_image(reference)
    clean = pd.read_csv(SPLITS / "locked_confirmation.csv", dtype={"image_id": str})
    sources = defaultdict(list)
    for row in clean[clean.dataset == "coco-rem"].sort_values("image_id").itertuples():
        # Match the outer split in evaluate_rubrics.py even if later annotations are missing.
        fold = int(hashlib.sha256(f"{SEED}:{row.image_id}".encode()).hexdigest(), 16) % 5
        sources[fold].append(row)

    rng = random.Random(SEED)
    pairs = list(combinations(FAMILIES, 2)) * 4
    for fold in range(5):
        for source, pair in zip(rng.sample(sources[fold], len(pairs)), pairs):
            image = cv2.imread(source.filepath, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            for family in pair:
                # Keep the direction of motion fixed along the severity ladder.
                seed = rng.randrange(2**32)
                for severity in (1, 3, 5):
                    variant = corrupt(image, family, severity, seed)
                    data = cv2.imencode(".png", variant, [cv2.IMWRITE_PNG_COMPRESSION, 2])[1].tobytes()
                    row = dict(image_id=f"{source.image_id}_{family}_{severity}", source_split="validation",
                               source_group_id=source.image_id, source_image_id=source.image_id, fold=fold,
                               corruption=family, severity=severity, seed=seed)
                    yield row, data, annotations[int(source.image_id)]


def bdd100k(categories):
    ids = {name: key for key, name in categories.items()}
    mapping = {"rider": "person", "pedestrian": "person", "bike": "bicycle", "motor": "motorcycle"}
    rng = random.Random(SEED)
    folder = DATA / "bdd100k/source"
    with ZipFile(folder / "bdd100k_images_100k.zip") as images, ZipFile(folder / "bdd100k_labels.zip") as labels:
        for split, count in (("train", 500), ("val", 1000)):
            names = sorted(n for n in images.namelist() if n.startswith(f"100k/{split}/") and n.endswith(".jpg"))
            for name in rng.sample(names, count):
                raw = json.loads(labels.read(name.replace(".jpg", ".json")))
                key = Path(name).stem
                assert raw["name"] == key and len(raw["frames"]) == 1
                targets = []
                for obj in raw["frames"][0]["objects"]:
                    if "box2d" not in obj or obj["category"] == "traffic sign":
                        continue
                    label = mapping.get(obj["category"], obj["category"])
                    b = obj["box2d"]
                    box = [b["x1"], b["y1"], b["x2"] - b["x1"], b["y2"] - b["y1"]]
                    targets.append(dict(id=obj["id"], category_id=ids[label], bbox=box, iscrowd=0,
                                        source_category=obj["category"], attributes=obj["attributes"]))
                row = dict(image_id=key, source_split="validation" if split == "val" else "train",
                           source_group_id=key, source_image_id=key, role="test" if split == "val" else "adaptation",
                           **raw["attributes"])
                yield row, images.read(name), targets


def prepare(name, samples, categories):
    folder = DATA / name / "images"
    folder.mkdir(parents=True, exist_ok=True)
    records, images, annotations, clipped, omitted = [], [], [], [], []
    for image_id, (row, data, targets) in enumerate(samples, 1):
        with Image.open(BytesIO(data)) as image:
            width, height = image.size
            suffix = ".png" if image.format == "PNG" else ".jpg"
        path = folder / (row["image_id"] + suffix)
        path.write_bytes(data)
        images.append(dict(id=image_id, file_name=path.name, width=width, height=height))
        first = len(annotations)
        for target in targets:
            ann = dict(target, id=len(annotations) + 1, image_id=image_id, source_annotation_id=target["id"])
            x, y, w, h = ann["bbox"]
            if name == "bdd100k" and (w == 0 or h == 0):
                omitted.append([row["image_id"], target["id"]])
                continue
            # Keep the original boxes in the source archive. Clip only actual frame overruns.
            if x < 0 or y < 0 or x + w > width or y + h > height:
                left, top = max(x, 0), max(y, 0)
                ann["bbox"] = [left, top, min(x + w, width) - left, min(y + h, height) - top]
                clipped.append(ann["id"])
            assert ann["bbox"][2] > 0 and ann["bbox"][3] > 0
            if name != "coco-c":
                ann["area"] = ann["bbox"][2] * ann["bbox"][3]
                ann.pop("segmentation", None)
            annotations.append(ann)
        targets = annotations[first:]
        objects = [target for target in targets if not target.get("iscrowd", 0)]
        records.append(dict(dataset=name, partition=name, filepath=str(path), coco_id=image_id,
                            object_count=len(objects), category_count=len({a["category_id"] for a in objects}),
                            crowd_present=len(objects) < len(targets), **row))

    manifest = pd.DataFrame(records)
    assert manifest.image_id.is_unique
    if "fold" in manifest:
        assert manifest.groupby("source_group_id").fold.nunique().max() == 1
    else:
        assert manifest.source_group_id.is_unique
    labels = dict(images=images, annotations=annotations, categories=[dict(id=k, name=v) for k, v in categories.items()])
    (folder / "_annotations.coco.json").write_text(json.dumps(labels, separators=(",", ":")))
    manifest.to_csv(SPLITS / f"{name}.csv", index=False)
    report = dict(seed=SEED, images=len(images), groups=manifest.source_group_id.nunique(), boxes=len(annotations),
                  clipped_annotation_ids=clipped, omitted_zero_area_sources=omitted,
                  empty_images=int((manifest.object_count == 0).sum()),
                  counts_by_category=dict(Counter(categories[a["category_id"]] for a in annotations)))
    (folder.parent / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{name}: {len(images)} images, {len(annotations)} boxes, {len(clipped)} clipped")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("coco-o", "coco-c", "bdd100k", "all"))
    args = parser.parse_args()
    reference = json.loads((ROOT / CONFIG["datasets"]["coco-rem"]["validation_annotations"]).read_text())
    categories = {c["id"]: c["name"] for c in reference["categories"]}
    if args.dataset in ("coco-o", "all"):
        prepare("coco-o", coco_o(categories), categories)
    if args.dataset in ("coco-c", "all"):
        prepare("coco-c", coco_c(reference), categories)
    if args.dataset in ("bdd100k", "all"):
        keep = json.loads((ROOT / "data/categories/bdd100k.json").read_text())
        common = {k: v for k, v in categories.items() if v in keep}
        prepare("bdd100k", bdd100k(common), common)


if __name__ == "__main__":
    main()
