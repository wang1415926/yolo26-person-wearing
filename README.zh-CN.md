# YOLO26 Person & Wearing

[![Hugging Face · Person v1](https://img.shields.io/badge/Hugging%20Face-Person%20v1-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/Vergissme/yolo26m-anime-person-seg)
[![Hugging Face · Wearing v3](https://img.shields.io/badge/Hugging%20Face-Wearing%20v3-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/Vergissme/yolo26m-clothing-shoes-seg)

[English](README.md) · **简体中文** · [评测数据](benchmarks/) · [权重清单](models.json) · [AGPL-3.0](LICENSE) · [训练指南](TRAINING.zh-CN.md)

**Person** 从插画中逐个提取人物，**Wearing** 从全身照片中分离衣物与鞋子。两套流程均可导出与原图等大的二值掩膜和透明 PNG 图层，便于后续合成。

**模型权重**　完整发布包内含两个可独立使用的 `.pt` 文件。仅使用源码时，从同一版本的 GitHub Releases 获取所需权重并放入 `weights/`。推理前自动核对 [SHA-256](SHA256SUMS)。

| 模型 | 文件 | 输入尺寸 | 默认置信度 |
|---|---|---:|---:|
| Person v1 | `yolo26m-person-v1-seg.pt` | 1024 | 0.30 |
| Wearing v3 | `yolo26m-wearing-v3-seg.pt` | 896 | 0.40 |

[本地部署与新图推理](#本地部署与新图推理) · [无需权重导出示例](#导出示例图层) · [训练与验证](TRAINING.zh-CN.md)

## Person · 动漫人物分割

![原图、原版 YOLO26m-seg 和 Person v1 的人物前景对比](examples/person-comparison.jpg)

原版模型截断了部分衣摆、头发和鞋子。Person v1 保留了更完整的人物轮廓，发丝附近仍有少量天空残留。图中展示置信度 0.30 下所有人物掩膜的并集。两套模型对两个人物均输出了三个预测，其中 Person 的两个掩膜重叠度达到 99.95% IoU。导出时可选择移除分数较低的重复掩膜。

[原始尺寸输入图](examples/crossing.png) · [原版预测](examples/baseline/) · [Person 预测](examples/person/)

### 与原版 YOLO26m-seg 对比

| 评测集 | 图片数 | 人物数 | 原版掩膜 AP | Person v1 掩膜 AP |
|---|---:|---:|---:|---:|
| 动漫验证集 | 220 | 482 | 20.33% | **72.67%** |
| 真人验证集 | 308 | 712 | **55.38%** | 51.53% |
| 合并验证集 | 528 | 1,194 | 41.07% | **60.11%** |
| 单独的真人测试集 | 45 | 77 | **56.81%** | 45.48% |

**Person 优先用于插画。** 在小规模真人测试集上，Person 漏检 25 人，原版 YOLO 漏检 11 人。通用真人照片建议优先使用原版模型。

### 多人插画有多少张能整图通过？

整图通过要求每个标注人物都有唯一匹配的预测，且无多检。220 张插画中有 154 张包含多个人物。最后两列对三套模型应用相同的掩膜去重规则。

| 模型 | 220 张原始 AP | 原始通过数 IoU ≥ 0.50 | 去重后 IoU ≥ 0.50 | 去重后 IoU ≥ 0.75 |
|---|---:|---:|---:|---:|
| 原版 YOLO26m-seg | 20.33% | 13 / 154 | 13 / 154 | 7 / 154 |
| Person v1 | 72.67% | 113 / 154 | **122 / 154** | **102 / 154** |
| 本地微调 RF-DETR Seg Medium | **77.79%** | 108 / 154 | 111 / 154 | 96 / 154 |

在置信度 0.30 下，去重使 Person 在 220 张图中的误检从 38 个降至 24 个，命中数保持 446 个。通过数受阈值影响。在同一验证集上分别搜索置信度阈值，两套专用模型未经去重的最高通过数均为 **117 / 154**。RF-DETR 的掩膜 AP 更高。动漫验证图与训练图来源相同，跨画风泛化能力仍需单独评测。

## Wearing · 衣物与鞋子分割

![原图、两类掩膜叠加与衣物和鞋子提取效果](examples/wearing-comparison.jpg)

青绿色表示衣物整体，珊瑚红表示鞋子。外套、上衣和裤子合为一个图层，每只鞋单独导出 PNG。[原始尺寸输入图](examples/plaza.png) · [Wearing 预测](examples/wearing/)

[原版分割模型](https://docs.ultralytics.com/tasks/segment/)缺少对应的衣物整体与鞋子类别。评测使用相同两类任务的本地微调 RF-DETR Seg Medium 作为参照，测试集包含 106 张照片。

| 类别 | 实例数 | Wearing v3 AP | RF-DETR AP | Wearing v3 F1 | RF-DETR F1 |
|---|---:|---:|---:|---:|---:|
| 衣物 | 106 | 81.85% | **83.77%** | **99.06%** | 96.33% |
| 鞋子 | 204 | 37.21% | **42.18%** | 81.98% | **84.54%** |

置信度 0.40、IoU ≥ 0.50 时，两套模型均匹配了 105 个衣物区域。Wearing 多检 1 个，RF-DETR 多检 7 个。提高到 IoU ≥ 0.75 后，Wearing 的鞋子召回率仅为 45.59%。用于合成前，建议复核鞋边。

两张示例输入图均为本项目新生成的素材，未参与评分。掩膜取自实际推理，未做人工修边。棋盘格表示透明区域。

## 导出示例图层

在项目目录中使用 Python 3.12 执行以下命令，每次导出使用空目录。

```bash
python -m pip install Pillow==12.2.0
python export.py examples/crossing.png examples/baseline/predictions.json --output outputs/stock
python export.py examples/crossing.png examples/person/predictions.json --dedupe --output outputs/person
python export.py examples/plaza.png examples/wearing/predictions.json --output outputs/wearing
python benchmarks/score.py
python benchmarks/score.py --sweep
```

- `overlay.png` 显示选中的掩膜。`<class>-union.png` 为该类全部掩膜的并集，前景值为 255。
- `<class>-NNN.png` 为原始尺寸的 RGBA 透明图层，序号对应原始预测顺序。
- `--dedupe` 在人物掩膜 IoU ≥ 0.90 时保留高分实例。`person-indices.json` 记录保留的序号，原始预测文件保持不变。
- `score.py` 仅依赖 Python 标准库，读取匿名置信度和 IoU 表，复算[动漫评测指标](benchmarks/anime.csv)。

## 本地部署与新图推理

先创建虚拟环境。

```bash
python -m venv .venv
```

Windows PowerShell 使用 `.\.venv\Scripts\Activate.ps1` 激活，Linux 或 macOS 使用 `source .venv/bin/activate`。使用 CUDA 时，先安装兼容的 [PyTorch 版本](https://pytorch.org/get-started/locally/)。实测环境为 Python 3.12、PyTorch 2.12 和 Ultralytics 8.4.52。

```bash
python -m pip install -r requirements.txt
```

将[清单](models.json)中对应的可信权重放入 `weights/`，或通过 `--weights-dir PATH` 指定目录。每条命令只需要对应的一个模型。`baseline` 使用清单中的原版 `yolo26m-seg.pt`，仅保留类别 0。基线对比为可选步骤，原版权重由 [Ultralytics](https://docs.ultralytics.com/tasks/segment/) 单独提供。

```bash
python predict.py person examples/crossing.png --output outputs/new-person
python predict.py wearing examples/plaza.png --output outputs/new-wearing
```

如需对比，在 `weights/` 放入匹配的原版模型后运行以下命令。

```bash
python predict.py baseline examples/crossing.png --output outputs/new-stock
```

默认使用 CPU。`--device 0` 选择第一块 CUDA 显卡，`--conf 0.45` 可覆盖预设置信度。推理额外保存 `predictions.json`，包含像素坐标 `[x1, y1, x2, y2]`、分数、文件哈希和逐实例掩膜文件名。将新生成的 JSON 与原始输入图传给 `export.py --dedupe` 即可再次导出并去重。

**使用自有模型。** 通过 `--custom PATH --sha256 HEX_DIGEST` 指定可信的 YOLO 分割权重。程序在加载前校验 SHA-256。`person` 要求仅有 `person` 类，`wearing` 要求依次为 `wearing, shoes`，`baseline` 从多类别模型中提取索引为 0 的 `person`。自有模型的 JSON 模型名带 `custom-` 前缀。

## 评测方法与推理耗时

掩膜 AP 采用 101 点插值，在 0.50 到 0.95 之间按 0.05 步长取十个 IoU 阈值并求平均。保留置信度 0.05 起的预测，在每张图、每个类别内按分数从高到低一对一匹配。除特别标注外，F1 和整图通过数使用 IoU 0.50。Person 置信度为 0.30，Wearing 为 0.40。528 张合并验证集由前两项构成。对照本地 YOLO 微调训练目录，未发现与评测图文件哈希相同的训练图片。

| 任务 | YOLO 输入尺寸 | RF 输入尺寸 | YOLO 中位数 / P95 | RF 中位数 / P95 |
|---|---:|---:|---:|---:|
| 220 张插画 | 1024 | 1008 | 21.28 / 24.75 ms | 69.95 / 74.11 ms |
| 106 张服饰照片 | 896 | 888 | 15.86 / 46.57 ms | 47.43 / 53.18 ms |

单张 RTX 4070 Ti SUPER，批量大小为 1，每个模型预热 10 次，交替执行并同步 CUDA。计时覆盖预处理、推理和结果传回 CPU，不含文件读写及 PNG 导出。两套模型均使用标准 Python `predict` 接口，RF-DETR 1.13.2 未启用推理优化。输入尺寸和训练方案存在差异，耗时仅描述本次部署。

[Person 数据](benchmarks/person.csv) · [Wearing 数据](benchmarks/wearing.csv) · [耗时数据](benchmarks/latency.csv) · [匿名评分输入](benchmarks/anime.json)

## 训练与验证

[中文训练指南](TRAINING.zh-CN.md)介绍数据准备、四套[运行配置](configs/)、分阶段训练、断点续训、验证和权重精简。可直接使用自备的 YOLO 分割数据。Wearing v3 从前两阶段的最佳检查点依次微调，训练分辨率 768，推荐推理分辨率 896。衣物标签可能包含随身配饰。

## 数据与许可

训练使用人物插画和服饰照片等第三方材料。原始图像与标注未随包分发，各自适用原有条款。复现实验需自行准备获授权的数据。

项目代码和两份微调权重按 [GNU AGPL-3.0](LICENSE) 提供。基于 [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) 8.4.52 构建。修改与上游声明见 [NOTICE.md](NOTICE.md)。
