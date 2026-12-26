# SPDX-License-Identifier: AGPL-3.0-only
# YOLO26 Person & Wearing contributors
"""Prepare compact segmentation weights from a trusted local Ultralytics best.pt."""
import argparse
import hashlib
from pathlib import Path

import torch


def compact(source, output):
    if output.suffix != ".pt" or output.exists():
        raise ValueError("Choose a new .pt filename")
    ckpt = torch.load(source, map_location="cpu", weights_only=False)
    model = ckpt.get("ema") or ckpt["model"]
    if list(model.names.values()) not in (["person"], ["wearing", "shoes"]):
        raise ValueError("Unexpected class layout")
    args = ckpt["train_args"]
    keys = ("task", "imgsz", "single_cls", "mask_ratio", "overlap_mask")
    model.args = {k: args[k] for k in keys}
    if model.args["task"] != "segment":
        raise ValueError("Expected a segmentation checkpoint")
    model.criterion = None
    model.eval().half().requires_grad_(False)
    public = {k: ckpt[k] for k in ("date", "version", "license", "docs")}
    public.update(model=model, train_args=model.args)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        torch.save(public, stream)
    with output.open("rb") as stream:
        print(hashlib.file_digest(stream, "sha256").hexdigest(), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compact(args.source, args.output)
