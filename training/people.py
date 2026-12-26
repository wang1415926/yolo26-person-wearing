# SPDX-License-Identifier: AGPL-3.0-only
# YOLO26 Person & Wearing contributors
import json
import random
from collections import defaultdict

import cv2
import numpy as np


ANIME_TRAIN_LIMIT = 6_000
ANIME_VAL_LIMIT = 600
ANIME_MIN_AREA_RATIO = 0.005
PHOTO_VAL_RATIO = 0.15
PHOTO_MIN_PERSON_AREA_RATIO = 0.002
MIN_POLYGON_IOU = 0.95
SEED = 26

HUMAN_TAGS = {
    "1girl", "2girls", "3girls", "4girls", "5girls", "6+girls", "multiple_girls",
    "1boy", "2boys", "3boys", "4boys", "5boys", "6+boys", "multiple_boys",
    "woman", "man", "female", "male",
}


def decode_compressed_rle(segmentation):
    height, width = segmentation["size"]
    encoded = segmentation["counts"]
    if isinstance(encoded, str):
        encoded = encoded.encode("ascii")
    counts = []
    position = 0
    while position < len(encoded):
        value = 0
        shift = 0
        more = True
        while more:
            byte = encoded[position] - 48
            position += 1
            value |= (byte & 0x1F) << (5 * shift)
            more = bool(byte & 0x20)
            if not more and (byte & 0x10):
                value |= -1 << (5 * (shift + 1))
            shift += 1
        if len(counts) > 2:
            value += counts[-2]
        counts.append(value)
    flat = np.zeros(height * width, dtype=np.uint8)
    cursor = 0
    foreground = False
    for run in counts:
        if run < 0 or cursor + run > flat.size:
            raise ValueError("invalid compressed RLE")
        if foreground:
            flat[cursor: cursor + run] = 1
        cursor += run
        foreground = not foreground
    if cursor != flat.size:
        raise ValueError(f"RLE length mismatch: {cursor} != {flat.size}")
    return flat.reshape((height, width), order="F")


def decode_segmentation(segmentation, width, height):
    if isinstance(segmentation, dict):
        mask = decode_compressed_rle(segmentation)
        if mask.shape != (height, width):
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        return mask
    mask = np.zeros((height, width), dtype=np.uint8)
    polygons = []
    for polygon in segmentation or []:
        if len(polygon) < 6:
            continue
        points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)
        polygons.append(np.rint(points).astype(np.int32))
    if polygons:
        cv2.fillPoly(mask, polygons, 1)
    return mask


def connect_components(mask):
    work = mask.copy()
    while True:
        count, labels = cv2.connectedComponents(work, connectivity=8)
        if count <= 2:
            return work
        components = []
        for value in range(1, count):
            ys, xs = np.where(labels == value)
            components.append(np.column_stack((xs, ys)))
        base = components[0]
        best = None
        for component_index, component in enumerate(components[1:], 1):
            base_sample = base[:: max(1, len(base) // 800)]
            component_sample = component[:: max(1, len(component) // 800)]
            delta = base_sample[:, None, :] - component_sample[None, :, :]
            distance = np.sum(delta * delta, axis=2)
            flat_index = int(np.argmin(distance))
            first, second = np.unravel_index(flat_index, distance.shape)
            candidate = (
                int(distance[first, second]),
                tuple(base_sample[first]),
                tuple(component_sample[second]),
                component_index,
            )
            if best is None or candidate[0] < best[0]:
                best = candidate
        cv2.line(work, best[1], best[2], 1, 1)


def rasterize_polygon(points, shape):
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 1)
    return mask


def mask_iou(first, second):
    intersection = int(np.logical_and(first, second).sum())
    union = int(np.logical_or(first, second).sum())
    return intersection / union if union else 1.0


def mask_to_polygon(mask):
    mask = (mask > 0).astype(np.uint8)
    if int(mask.sum()) < 20:
        return None, 0.0
    connected = connect_components(mask)
    contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None, 0.0
    contour = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(contour, True)
    for ratio in (0.002, 0.001, 0.0005, 0.0002, 0.0):
        if ratio:
            candidate = cv2.approxPolyDP(contour, perimeter * ratio, True)
        else:
            candidate = contour
        points = candidate.reshape(-1, 2).astype(np.float32)
        if len(points) < 3:
            continue
        reconstructed = rasterize_polygon(points, mask.shape)
        score = mask_iou(mask, reconstructed)
        if score >= MIN_POLYGON_IOU or ratio == 0.0:
            return points, score
    return None, 0.0


def format_yolo(points, width, height):
    if points is None or len(points) < 3:
        return None
    normalized = points.copy()
    normalized[:, 0] = np.clip(normalized[:, 0] / width, 0.0, 1.0)
    normalized[:, 1] = np.clip(normalized[:, 1] / height, 0.0, 1.0)
    values = ["0"]
    previous = None
    kept = []
    for x, y in normalized:
        point = (round(float(x), 6), round(float(y), 6))
        if point != previous:
            kept.append(point)
            previous = point
    if len(kept) > 2 and kept[0] == kept[-1]:
        kept.pop()
    if len(kept) < 3:
        return None
    for x, y in kept:
        values.extend((f"{x:.6f}", f"{y:.6f}"))
    return " ".join(values)


def explicit_human(annotation):
    tags = set(annotation.get("tag_string", "").split())
    return bool(tags & HUMAN_TAGS) and "no_humans" not in tags


def select_anime_train(annotation):
    data = json.loads(annotation.read_text(encoding="utf-8"))
    images = {item["id"]: item for item in data["images"]}
    by_image = defaultdict(list)
    for annotation in data["annotations"]:
        by_image[annotation["image_id"]].append(annotation)
    eligible = []
    for image_id, annotations in by_image.items():
        image = images[image_id]
        image_area = image["width"] * image["height"]
        if not all(explicit_human(annotation) for annotation in annotations):
            continue
        if not all(annotation["area"] / image_area >= ANIME_MIN_AREA_RATIO for annotation in annotations):
            continue
        eligible.append((image, annotations))
    random.Random(SEED).shuffle(eligible)
    return eligible[:ANIME_TRAIN_LIMIT], len(eligible)


def select_anime_val(detection_file, reference_file):
    detections = json.loads(detection_file.read_text(encoding="utf-8"))
    ground_truth = json.loads(reference_file.read_text(encoding="utf-8"))
    detection_images = {item["id"]: item for item in detections["images"]}
    detections_by_image = defaultdict(list)
    for annotation in detections["annotations"]:
        detections_by_image[annotation["image_id"]].append(annotation)
    eligible_files = []
    for image_id, annotations in detections_by_image.items():
        image = detection_images[image_id]
        image_area = image["width"] * image["height"]
        if all(explicit_human(annotation) for annotation in annotations) and all(
            annotation["area"] / image_area >= ANIME_MIN_AREA_RATIO for annotation in annotations
        ):
            eligible_files.append(image["file_name"])
    random.Random(SEED + 1).shuffle(eligible_files)
    eligible_files = set(eligible_files[:ANIME_VAL_LIMIT])
    gt_images = {item["id"]: item for item in ground_truth["images"] if item["file_name"] in eligible_files}
    by_image = defaultdict(list)
    for annotation in ground_truth["annotations"]:
        if annotation["image_id"] in gt_images:
            by_image[annotation["image_id"]].append(annotation)
    return [(gt_images[image_id], annotations) for image_id, annotations in by_image.items()], len(eligible_files)


def bbox_iou(first, second):
    ax, ay, aw, ah = first["bbox"]
    bx, by, bw, bh = second["bbox"]
    overlap_x = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    overlap_y = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    intersection = overlap_x * overlap_y
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0


def select_photo_cases(annotation):
    data = json.loads(annotation.read_text(encoding="utf-8"))
    person_id = next(category["id"] for category in data["categories"] if category["name"] == "person")
    images = {item["id"]: item for item in data["images"]}
    by_image = defaultdict(list)
    crowd_images = set()
    for annotation in data["annotations"]:
        if annotation["category_id"] != person_id:
            continue
        if annotation.get("iscrowd", 0):
            crowd_images.add(annotation["image_id"])
        elif isinstance(annotation.get("segmentation"), list):
            by_image[annotation["image_id"]].append(annotation)
    selected = []
    for image_id, annotations in by_image.items():
        if image_id in crowd_images:
            continue
        image = images[image_id]
        width, height = image["width"], image["height"]
        image_area = width * height
        if any(
            annotation["area"] / image_area < PHOTO_MIN_PERSON_AREA_RATIO
            or annotation["bbox"][2] < 12
            or annotation["bbox"][3] < 12
            for annotation in annotations
        ):
            continue
        touches_border = False
        for annotation in annotations:
            x, y, box_width, box_height = annotation["bbox"]
            if x <= 2 or y <= 2 or x + box_width >= width - 2 or y + box_height >= height - 2:
                touches_border = True
                break
        overlap = max(
            (
                bbox_iou(first, second)
                for index, first in enumerate(annotations)
                for second in annotations[index + 1:]
            ),
            default=0.0,
        )
        if touches_border or overlap >= 0.15:
            selected.append((image, annotations))
    random.Random(SEED + 2).shuffle(selected)
    val_count = round(len(selected) * PHOTO_VAL_RATIO)
    return selected[val_count:], selected[:val_count]


def convert_annotations(job):
    image, annotations = job
    width, height = image["width"], image["height"]
    lines = []
    image_audit = []
    for annotation in annotations:
        mask = decode_segmentation(annotation["segmentation"], width, height)
        points, score = mask_to_polygon(mask)
        line = format_yolo(points, width, height)
        if line is None or score < MIN_POLYGON_IOU:
            return None, None
        lines.append(line)
        image_audit.append(
            {
                "source": "",
                "split": "",
                "image": "",
                "annotation_id": annotation["id"],
                "mask_area": int(mask.sum()),
                "polygon_points": len(points),
                "reconstruction_iou": round(score, 6),
            }
        )
    return lines, image_audit
