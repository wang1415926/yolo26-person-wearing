# SPDX-License-Identifier: AGPL-3.0-only
# YOLO26 Person & Wearing contributors
"""Build YOLO segmentation datasets from local annotations into a new directory."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import random
import shutil

import cv2
import numpy as np
from PIL import Image

from training import people, clothes

ROOT = Path(__file__).resolve().parent


def setup(dest):
    dest.mkdir(parents=True, exist_ok=False)
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (dest / kind / split).mkdir(parents=True)


def place(src, dest, split, prefix, lines):
    stem = prefix + "_" + src.stem
    label = dest / "labels" / split / (stem + ".txt")
    if label.exists():
        raise ValueError(f"Duplicate sample {stem}")
    image = dest / "images" / split / (stem + src.suffix.lower())
    shutil.copyfile(src, image)
    label.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return image, label


def indexed_labels(path):
    with Image.open(path) as im:
        indexed = np.asarray(im.convert("L"))
    lines = []
    for idx in np.unique(indexed):
        if idx == 0:
            continue
        pts, score = people.mask_to_polygon((indexed == idx).astype(np.uint8))
        line = people.format_yolo(pts, indexed.shape[1], indexed.shape[0])
        if not line or score < people.MIN_POLYGON_IOU:
            return []
        lines.append(line)
    return lines


def convert(job):
    cv2.setNumThreads(1)
    return people.convert_annotations(job)[0]


def balance(buckets):
    rng = random.Random(260626)
    pools = {k: sorted(v, key=lambda item: (item[0], item[1].name)) for k, v in buckets.items()}
    n = len(pools["photo"]) + len(pools["indexed"])
    rng.shuffle(pools["art"])
    pools["art"] = sorted(pools["art"][:n], key=lambda item: item[1].name)
    for key in ("art", "photo", "indexed"):
        rows = pools[key]
        rng.shuffle(rows)
        boundary = round(len(rows) * 0.2)
        for i, (_, path, lines) in enumerate(rows):
            yield "val" if i < boundary else "train", key, path, lines


def person(src, dest, workers):
    art = src / "illustrations"
    photo = src / "photos"
    indexed = src / "indexed"
    buckets = {"art": [], "photo": [], "indexed": []}
    train, _ = people.select_anime_train(art / "train.json")
    val, _ = people.select_anime_val(art / "val.json", art / "instances.json")
    a, b = people.select_photo_cases(photo / "instances.json")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for key, split, folder, jobs in (
            ("art", "train", art / "train", train), ("art", "val", art / "val", val),
            ("photo", "train", photo / "images", a), ("photo", "val", photo / "images", b)
        ):
            for (image, _), lines in zip(jobs, pool.map(convert, jobs, chunksize=8)):
                if lines:
                    buckets[key].append((split, folder / Path(image["file_name"]).name, lines))
    paths = sorted((indexed / "images").glob("*.png"))
    random.Random(1).shuffle(paths)
    for i, path in enumerate(paths):
        lines = indexed_labels(indexed / "masks" / (path.stem + "_mask.png"))
        if lines:
            initial = "val" if i < round(0.15 * len(paths)) else "train"
            buckets["indexed"].append((initial, path, lines))
    if not all(buckets.values()):
        raise ValueError("Expected valid examples from all three sources")
    setup(dest)
    for split, key, path, lines in balance(buckets):
        place(path, dest, split, key, lines)


def polygons(folder, shoes):
    doc = json.loads((folder / "instances.json").read_bytes())
    images = {x["id"]: x for x in doc["images"]}
    labels = defaultdict(list)
    for obj in doc["annotations"]:
        image = images.get(obj["image_id"])
        if not image or not isinstance(obj.get("segmentation"), list):
            continue
        cls = int(obj["category_id"] in shoes)
        for poly in obj["segmentation"]:
            if not isinstance(poly, list) or len(poly) < 6:
                continue
            points = list(zip(poly[::2], poly[1::2]))
            line = clothes.format_line(cls, clothes.downsample(points), image["width"], image["height"])
            if line:
                labels[image["id"]].append(line)
    for uid, image in images.items():
        yield folder / "images" / Path(image["file_name"]).name, labels[uid]


def partition(items):
    # The second pass uses the ordering after the first pass, with the same seed.
    for _ in range(2):
        items.sort(key=lambda item: (item[0], item[1].name))
        selected = clothes.choose_val_items(items, val_ratio=0.1, seed=20260626)
        items = [("val" if img.name in selected else "train", img, lab) for _, img, lab in items]
    return items


def wearing(src, dest):
    early, final = dest / "garments", dest / "wearing"
    setup(early)
    setup(final)
    items = []
    # Names preserve the original within-split ordering on the second pass.
    for name, split, ids in (("street", "train", {3, 4}), ("catalog", "val", {23})):
        for path, lines in polygons(src / name, ids):
            place(path, early, split, name, lines)
            img, lab = place(path, final, split, name, lines)
            clothes.process_label_file(lab, img)
            items.append((split, img, lab))
    for split, img, lab in partition(items):
        if img.parent.name != split:
            for path in (img, lab):
                path.rename(path.parent.parent / split / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("person", "wearing"))
    parser.add_argument("--raw", type=Path, default=ROOT / "raw")
    parser.add_argument("--out", type=Path, default=ROOT / "data")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.task == "person":
        person(args.raw, args.out / "person", args.workers)
    else:
        wearing(args.raw, args.out)
    print("Prepared", args.task, "under", args.out)
