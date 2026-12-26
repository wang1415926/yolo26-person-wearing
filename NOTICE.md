# YOLO26 Person & Wearing

Version 1.0.0-rc.1 · 2026-12-26

Project contributors fine-tuned Ultralytics YOLO26m-seg for illustrated person instances and clothing / footwear segmentation. Person v1 was trained in June 2026. Wearing v3 was trained in three stages in June 2026. The resulting class heads and learned parameters differ from the original model. Release preparation on 2026-12-26 adapted the training and data-processing tools for portable paths, consolidated the stage configuration, and packaged inference checkpoints with training state and local paths removed.

- Project code and the two fine-tuned checkpoints are licensed under GNU Affero General Public License version 3. See [LICENSE](LICENSE). No warranty is provided.
- Upstream framework and base model © Ultralytics. [Ultralytics source, v8.4.52](https://github.com/ultralytics/ultralytics/tree/v8.4.52) · [Upstream license](https://github.com/ultralytics/ultralytics/blob/main/LICENSE). The framework is installed as an external dependency. Original base weights are separate.
- [Source and configuration guide](TRAINING.md) · [Checkpoint identifiers](models.json) · [Digests](SHA256SUMS).
- Training media and labels are excluded. The project license grants no rights to third-party datasets. Benchmark tables report local measurements. The supplied example inputs are project-generated demonstration materials.

## 中文说明

本项目以 Ultralytics YOLO26m-seg 为基础，于 2026 年 6 月微调类别头与模型参数。2026 年 12 月 26 日整理了可移植的数据处理与训练程序、阶段配置及精简权重。源码与两份微调权重适用 [AGPL-3.0](LICENSE)。上游框架和基座权重由 Ultralytics 提供。训练原图和标注不随包分发。示例输入图为项目生成素材。
