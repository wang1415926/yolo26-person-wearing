# YOLO26 Person & Wearing

[![Hugging Face · Person v1](https://img.shields.io/badge/Hugging%20Face-Person%20v1-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/Vergissme/yolo26m-anime-person-seg)
[![Hugging Face · Wearing v3](https://img.shields.io/badge/Hugging%20Face-Wearing%20v3-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/Vergissme/yolo26m-clothing-shoes-seg)

**English** · [简体中文](README.zh-CN.md) · [Benchmark data](benchmarks/) · [Checkpoint manifest](models.json) · [AGPL-3.0](LICENSE) · [Training guide](TRAINING.md)

**Person** isolates individual characters in illustrations. **Wearing** separates clothing from shoes in full-body photographs. Both workflows export original-size binary masks and transparent PNG layers for compositing.

**Model weights** · The full archive includes two standalone `.pt` files. For a source checkout, download the required file from the matching GitHub Release into `weights/`. Inference verifies its [SHA-256](SHA256SUMS) before loading.

| Model | Checkpoint | Input size | Confidence |
|---|---|---:|---:|
| Person v1 | `yolo26m-person-v1-seg.pt` | 1024 | 0.30 |
| Wearing v3 | `yolo26m-wearing-v3-seg.pt` | 896 | 0.40 |

[Run inference](#run-on-a-new-image) · [Export examples without weights](#export-the-examples) · [Train and validate](TRAINING.md)

## Person · illustrated characters

![Input, stock YOLO26m-seg and Person v1 foregrounds](examples/person-comparison.jpg)

The stock model clips the coat, hair and shoes. Person v1 retains more of both silhouettes, with a thin fringe of sky around the hair. The panels show the union of all predicted person masks at confidence 0.30. Both models return three detections for two characters. Two Person masks overlap by 99.95% IoU. The optional exporter removes the lower-scoring duplicate.

[Full-size input](examples/crossing.png) · [Stock outputs](examples/baseline/) · [Person outputs](examples/person/)

### Comparison with stock YOLO26m-seg

| Evaluation split | Images | People | Stock mask AP | Person v1 mask AP |
|---|---:|---:|---:|---:|
| Anime validation | 220 | 482 | 20.33% | **72.67%** |
| Photo validation | 308 | 712 | **55.38%** | 51.53% |
| Combined validation | 528 | 1,194 | 41.07% | **60.11%** |
| Separate photo test | 45 | 77 | **56.81%** | 45.48% |

**Choose Person for illustrations.** On the small photo test, Person missed 25 people and stock YOLO missed 11. For general photography, stock YOLO is the stronger starting point here.

### How often does a multi-character image pass?

A pass requires one matching prediction per annotated character and zero extra predictions. Of 220 illustrations, 154 contain multiple characters. The last two columns apply the same optional duplicate filter to each model.

| Model | Raw AP, 220 images | Raw passes at IoU ≥ 0.50 | Filtered passes ≥ 0.50 | Filtered passes ≥ 0.75 |
|---|---:|---:|---:|---:|
| Stock YOLO26m-seg | 20.33% | 13 / 154 | 13 / 154 | 7 / 154 |
| Person v1 | 72.67% | 113 / 154 | **122 / 154** | **102 / 154** |
| RF-DETR Seg Medium, local fine-tune | **77.79%** | 108 / 154 | 111 / 154 | 96 / 154 |

At confidence 0.30, duplicate filtering reduces Person false positives from 38 to 24 across 220 images and retains 446 matches. Counts depend on the threshold. Sweeping confidence on this same validation set gives both specialist models a best **raw** count of 117 / 154. RF-DETR leads on mask AP. The illustrations share a source with training data. These results do not establish performance on new art styles.

## Wearing · clothing and shoes

![Input, two-class prediction overlay and extracted clothing and shoes](examples/wearing-comparison.jpg)

Teal marks a combined clothing mask. Coral marks individual shoes. The jacket, shirt and trousers share one layer. The export includes a separate PNG for each shoe. [Full-size input](examples/plaza.png) · [Wearing outputs](examples/wearing/)

The [stock segmentation model](https://docs.ultralytics.com/tasks/segment/) lacks matching clothing and shoe classes. A local RF-DETR Seg Medium trained for the same two classes provides the comparison on 106 test photographs.

| Class | Instances | Wearing v3 AP | RF-DETR AP | Wearing v3 F1 | RF-DETR F1 |
|---|---:|---:|---:|---:|---:|
| Clothing | 106 | 81.85% | **83.77%** | **99.06%** | 96.33% |
| Shoes | 204 | 37.21% | **42.18%** | 81.98% | **84.54%** |

Both models matched 105 clothing regions at confidence 0.40 and IoU ≥ 0.50. Wearing produced one extra clothing prediction and RF-DETR produced seven. At IoU ≥ 0.75, Wearing recovered only 45.59% of shoes. Inspect shoe edges before compositing.

Both demonstration inputs were generated for this project and excluded from scoring. The masks come directly from inference. The checkerboard shows transparency. No manual mask corrections were applied.

## Export the examples

Python 3.12, from the project directory. Each command writes to a fresh folder.

```bash
python -m pip install Pillow==12.2.0
python export.py examples/crossing.png examples/baseline/predictions.json --output outputs/stock
python export.py examples/crossing.png examples/person/predictions.json --dedupe --output outputs/person
python export.py examples/plaza.png examples/wearing/predictions.json --output outputs/wearing
python benchmarks/score.py
python benchmarks/score.py --sweep
```

- `overlay.png` shows the selected masks. `<class>-union.png` is an 8-bit mask with foreground 255.
- `<class>-NNN.png` is a full-resolution RGBA cutout. Indices refer to the original detection order.
- `--dedupe` suppresses lower-scoring person masks at mask IoU ≥ 0.90. `person-indices.json` lists retained indices. Raw predictions stay intact.
- `score.py` recomputes [anime metrics](benchmarks/anime.csv) from anonymous confidence and IoU tables using the Python standard library.

## Run on a new image

Create a virtual environment.

```bash
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on Linux or macOS. For CUDA, select a compatible [PyTorch build](https://pytorch.org/get-started/locally/) first. The tested environment used Python 3.12, PyTorch 2.12 and Ultralytics 8.4.52.

```bash
python -m pip install -r requirements.txt
```

Place trusted files listed in [models.json](models.json) under `weights/` or supply `--weights-dir PATH`. Each command needs only the selected checkpoint. The `baseline` profile accepts the recorded stock `yolo26m-seg.pt` and selects class 0. Stock weights are optional and distributed separately by [Ultralytics](https://docs.ultralytics.com/tasks/segment/).

```bash
python predict.py person examples/crossing.png --output outputs/new-person
python predict.py wearing examples/plaza.png --output outputs/new-wearing
```

Optional baseline comparison with the matching stock checkpoint in `weights/`.

```bash
python predict.py baseline examples/crossing.png --output outputs/new-stock
```

CPU is the default. Use `--device 0` for the first CUDA GPU. Set `--conf 0.45` to override the profile. Each run also saves `predictions.json` with pixel coordinates `[x1, y1, x2, y2]`, scores, hashes and per-instance mask filenames. To filter a new Person run, pass its JSON and the unchanged input file to `export.py --dedupe`.

**Compatible local models.** Supply `--custom PATH --sha256 HEX_DIGEST` with a trusted YOLO segmentation checkpoint. The SHA-256 is checked before loading. The `person` profile expects a single `person` class. The `wearing` profile expects `wearing, shoes` in that order. The `baseline` profile selects `person` at index 0 from a multi-class model. Custom outputs carry a `custom-` prefix in the JSON model field.

## Benchmark protocol and latency

Mask AP averages 101-point interpolated precision over ten IoU thresholds from 0.50 to 0.95. Predictions start at confidence 0.05. Matching is greedy by descending score, one to one within each class and image. F1 and pass counts use IoU 0.50 unless specified. Person uses confidence 0.30 and Wearing uses 0.40. The 528-image row pools the first two splits. No byte-identical evaluation images were found in the corresponding local YOLO fine-tuning folders.

| Task | YOLO input | RF input | YOLO median / p95 | RF median / p95 |
|---|---:|---:|---:|---:|
| 220 illustrations | 1024 | 1008 | 21.28 / 24.75 ms | 69.95 / 74.11 ms |
| 106 fashion photos | 896 | 888 | 15.86 / 46.57 ms | 47.43 / 53.18 ms |

One RTX 4070 Ti SUPER, batch 1, ten warm-ups per model, alternating order, synchronized CUDA. Timings cover preprocessing, inference and returning CPU results. File I/O and PNG export are excluded. Both use the standard Python `predict` path, including unoptimized RF-DETR 1.13.2. Input sizes and training recipes differ. These figures describe these specific deployments.

[Person CSV](benchmarks/person.csv) · [Wearing CSV](benchmarks/wearing.csv) · [Latency CSV](benchmarks/latency.csv) · [Scoring inputs](benchmarks/anime.json)

## Training and validation

The [training guide](TRAINING.md) covers data conversion, four [run configurations](configs/), staged fine-tuning, resume, validation and checkpoint packaging. A local YOLO segmentation dataset can be used directly. Wearing v3 follows two earlier stages. Training uses 768 pixels in the final stage and the recommended inference size is 896. Clothing labels may include accessories.

## Data and license

Training used third-party illustrations and photographs of people and apparel. Original images and annotations are excluded and retain their respective terms. Retraining requires independently authorized data.

Project source and both fine-tuned checkpoints are provided under [GNU AGPL-3.0](LICENSE). Built with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) 8.4.52. See [NOTICE.md](NOTICE.md) for changes and upstream attribution.
