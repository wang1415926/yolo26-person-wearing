# SPDX-License-Identifier: AGPL-3.0-only
# YOLO26 Person & Wearing contributors
"""Export full-resolution masks and RGBA layers from recorded predictions."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageChops, ImageOps

COLORS = ["#11e6bd", "#ff7353", "#bc97ff", "#ffc548", "#61bcff"]
LABELS = {"person", "wearing", "shoes"}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_image(path):
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def duplicate(mask, area, kept):
    for previous, previous_area in kept:
        overlap = ImageChops.darker(previous, mask).histogram()[255]
        if overlap and overlap >= 0.9 * (area + previous_area - overlap):
            return True
    return False


def export(image, record, output, dedupe=False):
    data = json.loads(record.read_text(encoding="utf-8"))
    if sha(image) != data["input_sha256"]:
        raise ValueError("Input file differs from the recorded image")
    rgb = read_image(image)
    if list(rgb.size) != data["size"] or not set(data["classes"]) <= LABELS:
        raise ValueError("Invalid dimensions or classes")
    if output.exists() and output.resolve() != record.parent.resolve() and any(output.iterdir()):
        raise ValueError("Use an empty export directory")
    if dedupe and output.resolve() == record.parent.resolve():
        raise ValueError("Keep filtered layers separate from the raw predictions")
    output.mkdir(exist_ok=True, parents=True)
    overlay = rgb.copy()
    unions = {k: Image.new("L", rgb.size) for k in data["classes"]}
    kept = []
    indices = []
    for i, item in sorted(enumerate(data["detections"]), key=lambda x: -x[1]["score"]):
        name = item["class"]
        idx = data["classes"].index(name) if name != "person" else i
        color = COLORS[idx % len(COLORS)]
        filename = f"mask-{i:03d}.png"
        if item["mask"] != filename:
            raise ValueError("Unexpected mask name")
        with Image.open(record.parent / filename) as source:
            mask = source.convert("L")
        if mask.size != rgb.size:
            raise ValueError("Mask dimensions differ from the input")
        if dedupe and name == "person":
            area = mask.histogram()[255]
            if duplicate(mask, area, kept):
                continue
            kept.append((mask, area))
            indices.append(i)
        unions[name] = ImageChops.lighter(unions[name], mask)
        layer = rgb.copy()
        layer.putalpha(mask)
        layer.save(output / f"{name}-{i:03d}.png")
        tint = Image.blend(rgb, Image.new("RGB", rgb.size, color), 0.62)
        overlay.paste(tint, mask=mask)
    for name, mask in unions.items():
        mask.save(output / f"{name}-union.png")
    overlay.save(output / "overlay.png")
    if dedupe:
        (output / "person-indices.json").write_text(json.dumps(indices), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("record", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dedupe", action="store_true", help="Suppress duplicate person masks at IoU >= 0.90")
    args = parser.parse_args()
    if args.output.resolve() == args.record.parent.resolve():
        parser.error("Export to a separate directory")
    export(args.image, args.record, args.output, args.dedupe)
