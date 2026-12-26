# SPDX-License-Identifier: AGPL-3.0-only
# YOLO26 Person & Wearing contributors
"""Train or validate a single stage, or run the three-stage clothing pipeline."""
import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
STAGES = {
    "person": ("person", None, ["person"]),
    "wearing-v1": ("garments", None, ["wearing", "shoes"]),
    "wearing-v2": ("garments", "wearing-v1", ["wearing", "shoes"]),
    "wearing-v3": ("wearing", "wearing-v2", ["wearing", "shoes"]),
}


def data_config(folder, names, dest):
    for split in ("train", "val"):
        images = folder / "images" / split
        labels = folder / "labels" / split
        files = [p for p in images.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp")]
        if not files or len({p.stem for p in files}) != len(files):
            raise ValueError(f"Missing images or ambiguous stems in {images}")
        for image in files:
            label = labels / (image.stem + ".txt")
            if not label.is_file():
                raise ValueError(f"Missing {label}. Use an empty file for a negative example.")
    config = dict(path=folder.resolve().as_posix(), train="images/train", val="images/val", names=names)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return str(dest.resolve())


def run(args, stage):
    from ultralytics import YOLO

    directory, parent, names = STAGES[stage]
    project = args.project.resolve()
    checkpoint = args.weights or (project / parent / "weights/best.pt" if parent else ROOT / "weights/yolo26m-seg.pt")
    checkpoint = (args.resume or checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Provide a local checkpoint: {checkpoint}")
    net = YOLO(str(checkpoint))
    if net.task != "segment":
        raise ValueError("Expected a YOLO segmentation model")
    if args.resume:
        if args.resume.resolve().parents[1] != project / stage:
            raise ValueError("Resume the matching stage under --project")
        net.train(resume=True, device=args.device)
        return
    config = yaml.safe_load((ROOT / "configs" / f"{stage}.yaml").read_text(encoding="utf-8"))
    for key in ("imgsz", "epochs", "batch", "workers"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    data = data_config(args.data_root / directory, names, project / "configs" / (stage + ".yaml"))
    settings = dict(data=data, device=args.device, project=str(project))
    if args.validate:
        if list(net.names.values()) != names:
            raise ValueError("Specify a matching trained checkpoint with --weights")
        metrics = net.val(**settings, name=stage + "-val", imgsz=args.imgsz or (896 if stage == "wearing-v3"
                          else config["imgsz"]), batch=config["batch"], workers=config["workers"], split="val")
        print("Mask mAP50-95", metrics.seg.map)
    else:
        if (project / stage).exists():
            raise FileExistsError(f"Use a fresh --project directory or --resume for {stage}")
        if args.no_amp:
            config["amp"] = False
        net.train(**settings, **config, name=stage)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=[*STAGES, "wearing"])
    p.add_argument("--data-root", type=Path, default=ROOT / "data")
    p.add_argument("--project", type=Path, default=ROOT / "runs")
    p.add_argument("--device", default="0", help="CUDA index or cpu")
    p.add_argument("--weights", type=Path, help="Trusted local base, previous best or validation weights")
    p.add_argument("--resume", type=Path, help="Resume an interrupted run from its own last.pt")
    p.add_argument("--validate", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    for key in ("batch", "workers", "imgsz", "epochs"):
        p.add_argument("--" + key, type=int)
    args = p.parse_args()
    if args.resume and (args.validate or args.weights or args.stage == "wearing" or args.no_amp
                        or any(getattr(args, k) is not None for k in ("batch", "workers", "imgsz", "epochs"))):
        p.error("Resume a single stage with its saved settings")
    if args.validate and (not args.weights or args.stage == "wearing"):
        p.error("Choose a single stage and provide --weights")
    if args.stage == "wearing":
        for stage in ("wearing-v1", "wearing-v2", "wearing-v3"):
            run(args, stage)
            args.weights = None
    else:
        run(args, args.stage)


if __name__ == "__main__":
    main()
