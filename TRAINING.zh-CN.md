# 训练与验证

[English](TRAINING.md) · 简体中文 · [推理说明](README.zh-CN.md)

在项目根目录使用 Python 3.12 和 [requirements.txt](requirements.txt) 中的依赖。先安装适配硬件的 PyTorch 版本。将可信的[原版分割权重](https://docs.ultralytics.com/tasks/segment/)放到 `weights/yolo26m-seg.pt`，或使用 `--weights PATH` 指定。原始基座的 SHA-256 记录在 [models.json](models.json) 的 `baseline` 项下。仅加载可信的 PyTorch 文件。

## 1. 准备数据

可以直接使用现有 YOLO 分割标签，也可以使用文末的原始标注转换程序。数据需取得相应用途的授权。程序不会自动下载数据。原始图片、标注包及样本编号未随包发布，使用其他数据会得到不同的权重。

```text
data/
  person/     images/{train,val}/    labels/{train,val}/
  garments/   images/{train,val}/    labels/{train,val}/
  wearing/    images/{train,val}/    labels/{train,val}/
```

每张图片对应一个同名文本文件。每行一个多边形，格式为 `class_id x1 y1 x2 y2 ...`，坐标归一化，至少三个顶点。负样本使用空文件。人物使用 `0 person`。两个服饰目录均为 `0 wearing` 和 `1 shoes`。前两阶段按单件衣物标注，最后阶段合并衣物区域，保留单独的鞋子实例。单独执行某一阶段，只需准备该阶段的目录。训练程序自动在 `runs/configs/` 下生成数据 YAML 文件。

## 2. 启动训练

```bash
python train.py person --device 0
python train.py wearing --device 0
```

| 阶段 | 目录 | 初始化 | 尺寸 | 批量 | 轮数上限 / 历史记录 |
|---|---|---|---:|---:|---:|
| [person](configs/person.yaml) | person | yolo26m-seg | 1024 | 4 | 100 / 100 |
| [wearing-v1](configs/wearing-v1.yaml) | garments | yolo26m-seg | 640 | 16 | 41 / 41 |
| [wearing-v2](configs/wearing-v2.yaml) | garments | wearing-v1 best | 768 | 8 | 80 / 53 |
| [wearing-v3](configs/wearing-v3.yaml) | wearing | wearing-v2 best | 768 | 10 | 100 / 45 |

`wearing` 依次运行 v1 → v2 → v3。每个新阶段使用上阶段的最佳权重重新初始化优化器。已有可信的 v2 权重时，可用 `python train.py wearing-v3 --weights PATH` 单独训练最后阶段。历史 v2 从 epoch20 续训，批量大小为 8。配置来自实际运行记录。可移植入口替换了本地绝对路径，保留原有早停策略。实际运行轮数由新数据和验证结果决定。

- `--data-root DIR` 和 `--project DIR` 指定数据目录与训练输出目录。已有训练目录受到保护。
- `--device cpu --workers 0 --batch 2 --no-amp` 可用于 CPU 训练。显存或内存不足时可降低 `--imgsz`。这些覆盖参数会改变原始训练方案。
- 中断续训示例为 `python train.py wearing-v2 --resume runs/wearing-v2/weights/last.pt --device 0`。保留原始数据与输出路径。该阶段结束后单独启动下一阶段。精简发布权重不含优化器状态。

## 3. 验证与权重精简

```bash
python train.py person --validate --weights weights/yolo26m-person-v1-seg.pt --device 0
python train.py wearing-v3 --validate --weights weights/yolo26m-wearing-v3-seg.pt --device 0
python make_weights.py runs/person/weights/best.pt outputs/person.pt
python make_weights.py runs/wearing-v3/weights/best.pt outputs/wearing.pt
```

验证入口在本地验证集上计算 Ultralytics 指标。首页对比表使用单独的评测划分和匹配规则。执行 `python benchmarks/score.py` 可在没有原图的情况下复算动漫得分。权重精简工具读取可信训练存档，优先选择 EMA 模型，保留模型和关键元数据并输出新哈希。新权重可通过 `predict.py` 的 `--custom PATH --sha256 DIGEST` 参数加载。

## 可选的原始标注转换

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

使用新输出目录。转换时复制图片，两种服饰布局分别保留副本。JSON 使用 `images`、`annotations`、`categories` 数组，记录图片 ID、文件名、宽高和实例多边形。人物转换也支持压缩 RLE。

**人物**使用前三个目录。插画检测标注包含 `tag_string` 与 `area`，验证参考标注通过文件名关联实例掩膜。照片标注提供 person 类别、`area`、`bbox` 和人群标记。索引图使用 PNG 与对应的 `<stem>_mask.png`，背景为 0，每个人物用独立正整数表示。[转换程序](training/people.py)最多抽取 6,000 张训练插画和 600 张验证插画，按人物标签、面积、遮挡及裁切条件筛选，多边形重建 IoU 至少为 0.95。转换后插画数量上限为真人图总量。各组以种子 260626 按约 80/20 重新划分。历史训练集和验证集分别为 1,763 张和 441 张。

**服饰**使用后两个目录。初始训练源的类别 3、4 映射为鞋子，初始验证源的类别 23 映射为鞋子。其他多边形均并入衣物类，含部分配饰。不同标签体系需在 [prepare.py](prepare.py) 调整映射。[转换程序](training/clothes.py)去除重复标注，按空间距离聚合衣物，连接分离区域，保留鞋子实例。使用种子 20260626 两次分层划分以复现历史顺序。初始训练和验证为 52,377 / 1,158 张，最终为 48,181 / 5,354 张。后期验证集部分图片参加过早期训练，最终比较应使用额外保留的测试集。
