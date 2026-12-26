# Training and validation

[English](TRAINING.md) · [简体中文](TRAINING.zh-CN.md) · [Inference](README.md)

Run from the project root with Python 3.12 and the dependencies in [requirements.txt](requirements.txt). Install the PyTorch build for the target hardware first. Supply trusted local [YOLO26m-seg starting weights](https://docs.ultralytics.com/tasks/segment/) at `weights/yolo26m-seg.pt` or pass `--weights PATH`. The starting SHA-256 is recorded under `baseline` in [models.json](models.json). Load only trusted PyTorch files.

## 1. Supply data

Choose **existing YOLO labels** or the **raw adapters** below. Data must be authorized for the intended use. The scripts do not download datasets. The reference images, annotation archives and sample identities are excluded, so different inputs will give different checkpoints.

```text
data/
  person/     images/{train,val}/    labels/{train,val}/
  garments/   images/{train,val}/    labels/{train,val}/
  wearing/    images/{train,val}/    labels/{train,val}/
```

Each image needs a matching text file. One polygon per line, `class_id x1 y1 x2 y2 ...` with normalized coordinates and at least three vertices. Use an empty file for a negative. Person uses `0 person`. Both clothing datasets use `0 wearing` and `1 shoes`. The early stages use individual clothing polygons. The final stage uses merged clothing regions and separate shoes. A single-stage run only needs its own folder. The training entry point writes dataset YAML files under `runs/configs/`.

## 2. Run training

```bash
python train.py person --device 0
python train.py wearing --device 0
```

| Stage | Folder | Initialization | Size | Batch | Epoch cap / logged |
|---|---|---|---:|---:|---:|
| [person](configs/person.yaml) | person | yolo26m-seg | 1024 | 4 | 100 / 100 |
| [wearing-v1](configs/wearing-v1.yaml) | garments | yolo26m-seg | 640 | 16 | 41 / 41 |
| [wearing-v2](configs/wearing-v2.yaml) | garments | wearing-v1 best | 768 | 8 | 80 / 53 |
| [wearing-v3](configs/wearing-v3.yaml) | wearing | wearing-v2 best | 768 | 10 | 100 / 45 |

`wearing` runs v1 → v2 → v3. Each new stage starts a fresh optimizer from the previous best checkpoint. Use `python train.py wearing-v3 --weights PATH` to start the last stage from a trusted v2 file. The v2 run originally resumed from epoch20 with batch 8. Profiles reflect the executed settings. The portable launcher replaces absolute paths and lets the trainer handle early stopping. Logged counts are historical observations.

- `--data-root DIR` and `--project DIR` change data and run roots. Existing run directories are protected.
- `--device cpu --workers 0 --batch 2 --no-amp` selects CPU training. Reduce `--imgsz` if needed. Overrides change the recipe.
- To resume an unfinished run, use `python train.py wearing-v2 --resume runs/wearing-v2/weights/last.pt --device 0` with its original project and data paths. Then start the next stage explicitly. Final inference checkpoints omit optimizer state.

## 3. Validate and package

```bash
python train.py person --validate --weights weights/yolo26m-person-v1-seg.pt --device 0
python train.py wearing-v3 --validate --weights weights/yolo26m-wearing-v3-seg.pt --device 0
python make_weights.py runs/person/weights/best.pt outputs/person.pt
python make_weights.py runs/wearing-v3/weights/best.pt outputs/wearing.pt
```

Validation uses the local validation split and Ultralytics metrics. The comparison tables in the README use separate evaluation splits and matching conventions. Recompute the illustration table without images via `python benchmarks/score.py`. The conversion tool loads a trusted training checkpoint, selects EMA when present, keeps the model and essential metadata, and prints a new digest. For a new model, use `predict.py` with `--custom PATH --sha256 DIGEST`.

## Optional raw adapters

```text
raw/
  illustrations/  train/  val/  train.json  val.json  instances.json
  photos/         images/  instances.json
  indexed/        images/  masks/
  street/         images/  instances.json
  catalog/        images/  instances.json
```

```bash
python prepare.py person --raw raw --out data
python prepare.py wearing --raw raw --out data
```

Choose new output folders. Images are copied. The two clothing layouts use separate copies. JSON inputs contain `images`, `annotations` and `categories` arrays with image IDs, basenames, dimensions and instance polygons or compressed RLE where supported.

**Person** uses all three upper folders. Illustration detection records include `tag_string` and `area`. The validation reference uses matching filenames and instance masks. Photo records include person category, `area`, `bbox` and crowd flags. Indexed images use PNG with corresponding `<stem>_mask.png`, zero background and one positive value per person. [Conversion](training/people.py) samples up to 6,000 training and 600 validation illustrations, filters person tags and areas, selects overlapping or cropped photo subjects, and enforces polygon reconstruction IoU ≥ 0.95. After conversion, illustration count is capped at the combined real-image count. Each group is split approximately 80/20 with seed 260626. Reference sizes were 1,763 / 441.

**Wearing** uses the last two folders. The initial training source maps IDs 3 and 4 to shoes. The initial validation source maps ID 23 to shoes. Other polygons become clothing, including accessories. Adjust these IDs in [prepare.py](prepare.py) for different schemas. [Conversion](training/clothes.py) deduplicates records, clusters garments by proximity and joins disconnected regions while retaining shoes. Two stratified split passes with seed 20260626 reproduce the historical ordering. Initial sizes were 52,377 / 1,158 and final sizes were 48,181 / 5,354. Some later validation images were used for training in earlier stages. Use a separate untouched test set for final comparisons.
