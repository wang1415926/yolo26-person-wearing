# SPDX-License-Identifier: AGPL-3.0-only
# YOLO26 Person & Wearing contributors
"""Run a local YOLO segmentation checkpoint and export individual masks."""
import argparse
import json
from pathlib import Path

from PIL import Image
from export import export, read_image, sha

ROOT = Path(__file__).resolve().parent
MODELS = json.loads((ROOT / "models.json").read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("image", type=Path)
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "weights")
    parser.add_argument("--device", default="cpu", help="cpu or CUDA device number")
    parser.add_argument("--conf", type=float)
    parser.add_argument("--custom", type=Path, help="Trusted compatible YOLO .pt file")
    parser.add_argument("--sha256", help="Expected SHA-256 for --custom")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = MODELS[args.model]
    if (args.custom is None) != (args.sha256 is None):
        parser.error("Use --custom and --sha256 together")
    path = (args.custom or args.weights_dir / spec["file"]).resolve()
    digest = args.sha256.lower() if args.custom else spec["sha256"]
    if not path.is_file():
        parser.error(f"Missing {path.name}. Supply a trusted checkpoint with --weights-dir.")
    if sha(path) != digest:
        parser.error(f"SHA-256 mismatch for {path.name}")
    conf = args.conf if args.conf is not None else spec["conf"]
    if not 0 <= conf <= 1:
        parser.error("Expected a confidence threshold between 0 and 1")
    out = args.output
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("Use an empty output directory to avoid mixing predictions")
    from ultralytics import YOLO
    net = YOLO(str(path))
    classes = spec["classes"]
    baseline = args.model == "baseline"
    names = [net.names[0]] if baseline else list(net.names.values())
    if net.task != "segment" or names != classes:
        parser.error("Unexpected task or class order")
    rgb = read_image(args.image)
    result = net.predict(rgb, imgsz=spec["imgsz"], conf=conf, device=args.device,
                         classes=[0] if baseline else None, retina_masks=True,
                         max_det=300 if args.model == "wearing" else 100,
                         half=False, verbose=False, save=False)[0].cpu()
    out.mkdir(parents=True, exist_ok=True)
    items = []
    for i, box in enumerate(result.boxes):
        name = classes[int(box.cls.item())]
        item = dict(xyxy=[round(v, 2) for v in box.xyxy[0].tolist()],
                    score=round(box.conf.item(), 6), **{"class": name})
        item["mask"] = f"mask-{i:03d}.png"
        mask = result.masks.data[i].numpy()
        Image.fromarray((mask > 0.5).astype("uint8") * 255).save(out / item["mask"])
        items.append(item)
    info = dict(model=("custom-" if args.custom else "") + args.model,
                weights_sha256=digest, input_sha256=sha(args.image),
                size=rgb.size, classes=classes, imgsz=spec["imgsz"], conf=conf, detections=items)
    record = out / "predictions.json"
    record.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    export(args.image, record, out)
    print(f"{args.model} | {len(items)} predictions | {out}")


if __name__ == "__main__":
    main()
