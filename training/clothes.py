# SPDX-License-Identifier: AGPL-3.0-only
# YOLO26 Person & Wearing contributors
from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class Instance:
    cls: int
    coords: list[float]
    raw: str
    bbox: tuple[float, float, float, float]


class DSU:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def parse_label_line(line: str) -> Instance | None:
    parts = line.strip().split()
    if len(parts) < 7 or (len(parts) - 1) % 2:
        return None
    try:
        cls = int(float(parts[0]))
        coords = [min(1.0, max(0.0, float(x))) for x in parts[1:]]
    except ValueError:
        return None
    xs = coords[0::2]
    ys = coords[1::2]
    if len(xs) < 3:
        return None
    return Instance(cls=cls, coords=coords, raw=line.strip(), bbox=(min(xs), min(ys), max(xs), max(ys)))


def dedupe_preserve_order(lines: Iterable[str]) -> tuple[list[str], int]:
    seen: set[str] = set()
    out: list[str] = []
    dupes = 0
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s in seen:
            dupes += 1
            continue
        seen.add(s)
        out.append(s)
    return out, dupes


def bbox_area(b: tuple[float, float, float, float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def expanded_intersects(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    x_margin: float,
    y_margin: float,
) -> bool:
    return not (
        a[2] + x_margin < b[0]
        or b[2] + x_margin < a[0]
        or a[3] + y_margin < b[1]
        or b[3] + y_margin < a[1]
    )


def likely_same_person(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    x_margin: float = 0.035,
    y_margin: float = 0.075,
) -> bool:
    if expanded_intersects(a, b, x_margin, y_margin):
        return True

    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    overlap_x = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    min_width = max(1e-6, min(ax2 - ax1, bx2 - bx1))
    vertical_gap = max(0.0, max(ay1, by1) - min(ay2, by2))
    center_gap = abs(((ax1 + ax2) / 2.0) - ((bx1 + bx2) / 2.0))

    # Same person's garments often stack vertically with strong x-overlap, while
    # adjacent people usually separate horizontally. Keep this conservative.
    return (overlap_x / min_width >= 0.25 and vertical_gap <= 0.14) or (
        center_gap <= 0.12 and vertical_gap <= 0.09
    )


def cluster_instances(instances: list[Instance]) -> list[list[Instance]]:
    if not instances:
        return []
    dsu = DSU(len(instances))
    for i in range(len(instances)):
        for j in range(i + 1, len(instances)):
            if likely_same_person(instances[i].bbox, instances[j].bbox):
                dsu.union(i, j)
    groups: dict[int, list[Instance]] = defaultdict(list)
    for idx, inst in enumerate(instances):
        groups[dsu.find(idx)].append(inst)
    return list(groups.values())


def render_group_mask(group: list[Instance], width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    polys = []
    for inst in group:
        pts = np.array(
            [
                [round(inst.coords[i] * (width - 1)), round(inst.coords[i + 1] * (height - 1))]
                for i in range(0, len(inst.coords), 2)
            ],
            dtype=np.int32,
        )
        if len(pts) >= 3:
            polys.append(pts)
    if polys:
        cv2.fillPoly(mask, polys, 255)
    return mask


def close_small_gaps(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape[:2]
    k = max(3, int(round(min(w, h) * 0.018)))
    if k % 2 == 0:
        k += 1
    kernel = np.ones((k, k), np.uint8)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    return closed


def bridge_disconnected_contours(mask: np.ndarray, contours: list[np.ndarray]) -> np.ndarray:
    """Connect same-person disconnected garment pieces with narrow bridges.

    YOLO polygon labels cannot store several disconnected polygons as a single
    instance. A convex hull is too aggressive for hats + torso + pants because
    it may swallow the face/background. Thin bridges keep one instance while
    preserving most of the original garment silhouette.
    """
    if len(contours) <= 1:
        return mask

    h, w = mask.shape[:2]
    bridged = mask.copy()
    thickness = max(2, int(round(min(w, h) * 0.006)))

    components = []
    for contour in contours:
        pts = contour.reshape(-1, 2)
        if len(pts) == 0:
            continue
        center = pts.mean(axis=0)
        components.append({"pts": pts.astype(np.int32), "center": center})
    if len(components) <= 1:
        return mask

    # Start from the largest component, then attach the nearest remaining
    # component by closest boundary points.
    components.sort(key=lambda c: -len(c["pts"]))
    connected_pts = components[0]["pts"]
    remaining = components[1:]

    while remaining:
        best_idx = 0
        best_pair: tuple[np.ndarray, np.ndarray] | None = None
        best_dist = float("inf")
        for idx, comp in enumerate(remaining):
            a = connected_pts.astype(np.float32)
            b = comp["pts"].astype(np.float32)
            # Contours are already simplified by OpenCV; broadcasting is fine
            # for the small number of points per garment.
            diff = a[:, None, :] - b[None, :, :]
            dist2 = np.einsum("ijk,ijk->ij", diff, diff)
            flat = int(dist2.argmin())
            ia, ib = divmod(flat, dist2.shape[1])
            if float(dist2[ia, ib]) < best_dist:
                best_dist = float(dist2[ia, ib])
                best_idx = idx
                best_pair = (connected_pts[ia], comp["pts"][ib])
        if best_pair is not None:
            p1, p2 = best_pair
            cv2.line(bridged, tuple(map(int, p1)), tuple(map(int, p2)), 255, thickness=thickness)
        connected_pts = np.vstack([connected_pts, remaining[best_idx]["pts"]])
        remaining.pop(best_idx)

    # A tiny close smooths bridge endpoints without creating a hull-like blob.
    k = max(3, thickness * 2 + 1)
    kernel = np.ones((k, k), np.uint8)
    return cv2.morphologyEx(bridged, cv2.MORPH_CLOSE, kernel, iterations=1)


def contour_to_yolo_line(mask: np.ndarray, width: int, height: int, cls: int = 0) -> str | None:
    mask = close_small_gaps(mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= 6]
    if not contours:
        return None

    if len(contours) > 1:
        mask = bridge_disconnected_contours(mask, contours)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = [c for c in contours if cv2.contourArea(c) >= 6]
        if not contours:
            return None

    if len(contours) == 1:
        contour = contours[0]
    else:
        # Very rare fallback if bridge rasterization still leaves islands.
        contour = max(contours, key=cv2.contourArea)

    peri = cv2.arcLength(contour, True)
    eps = max(0.75, peri * 0.003)
    approx = cv2.approxPolyDP(contour, eps, True)
    while len(approx) > 240:
        eps *= 1.35
        approx = cv2.approxPolyDP(contour, eps, True)
    pts = approx.reshape(-1, 2)
    if len(pts) < 3:
        x, y, bw, bh = cv2.boundingRect(contour)
        pts = np.array([[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]], dtype=np.float32)

    coords: list[str] = []
    for x, y in pts:
        nx = min(1.0, max(0.0, float(x) / max(1, width - 1)))
        ny = min(1.0, max(0.0, float(y) / max(1, height - 1)))
        coords.append(f"{nx:.6f}")
        coords.append(f"{ny:.6f}")
    return f"{cls} " + " ".join(coords)


def image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size


def process_label_file(label_path: Path, image_path: Path) -> dict[str, int]:
    raw_lines = label_path.read_text(encoding="utf-8").splitlines() if label_path.exists() else []
    unique_lines, duplicate_removed = dedupe_preserve_order(raw_lines)
    parsed: list[Instance] = []
    invalid = 0
    for line in unique_lines:
        inst = parse_label_line(line)
        if inst is None:
            invalid += 1
            continue
        parsed.append(inst)

    wearing = [x for x in parsed if x.cls == 0]
    others = [x for x in parsed if x.cls != 0]

    width, height = image_size(image_path)
    groups = cluster_instances(wearing)
    merged_lines: list[str] = []
    for group in groups:
        mask = render_group_mask(group, width, height)
        line = contour_to_yolo_line(mask, width, height, cls=0)
        if line:
            merged_lines.append(line)

    # Preserve non-wearing instances after dedupe. In this dataset that is shoes.
    other_lines = [x.raw for x in others]
    out_lines = merged_lines + other_lines
    label_path.write_text(("\n".join(out_lines) + "\n") if out_lines else "", encoding="utf-8")
    return {
        "raw_lines": len([x for x in raw_lines if x.strip()]),
        "duplicate_removed": duplicate_removed,
        "invalid_removed": invalid,
        "wearing_before": len(wearing),
        "wearing_after": len(merged_lines),
        "other_after": len(other_lines),
        "changed": int(unique_lines != out_lines),
    }


def label_signature(label: Path) -> str:
    has_wearing = False
    has_shoes = False
    count = 0
    if label.exists():
        for line in label.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if not parts:
                continue
            count += 1
            if parts[0] == "0":
                has_wearing = True
            elif parts[0] == "1":
                has_shoes = True
    if count == 0:
        density = "empty"
    elif count <= 2:
        density = "few"
    elif count <= 5:
        density = "mid"
    else:
        density = "many"
    return f"w{int(has_wearing)}s{int(has_shoes)}_{density}"


def source_prefix(stem: str) -> str:
    return stem.split("_", 1)[0] if "_" in stem else "other"


def choose_val_items(items: list[tuple[str, Path, Path]], val_ratio: float, seed: int) -> set[str]:
    rng = random.Random(seed)
    buckets: dict[str, list[tuple[str, Path, Path]]] = defaultdict(list)
    for item in items:
        _, img, label = item
        buckets[f"{source_prefix(img.stem)}::{label_signature(label)}"].append(item)

    val_names: set[str] = set()
    for bucket_items in buckets.values():
        bucket_items = bucket_items[:]
        rng.shuffle(bucket_items)
        n = len(bucket_items)
        n_val = int(round(n * val_ratio))
        if n >= 10 and n_val == 0:
            n_val = 1
        for _, img, _ in bucket_items[:n_val]:
            val_names.add(img.name)
    return val_names


def clamp(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def format_line(class_id, points, width, height):
    if len(points) < 3:
        return None
    values = [str(class_id)]
    cleaned = []
    last = None
    for x, y in points:
        x = clamp(x / width)
        y = clamp(y / height)
        point = (round(x, 6), round(y, 6))
        if point != last:
            cleaned.append(point)
            last = point
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    if len(cleaned) < 3:
        return None
    for x, y in cleaned:
        values.append(f"{x:.6f}")
        values.append(f"{y:.6f}")
    return " ".join(values)


def downsample(points, max_points=250):
    if len(points) <= max_points:
        return points
    step = math.ceil(len(points) / max_points)
    sampled = points[::step]
    return sampled if len(sampled) >= 3 else points[:max_points]
