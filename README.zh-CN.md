<div align="center">

# 🍅 TomaLite-YOLO

**Lightweight Tomato Ripeness Detection for Robotic Harvesting**

面向采摘机器人的轻量化番茄成熟度检测

[English](README.md) · [快速上手](#快速上手) · [模型与权重](#模型与权重) · [实验条件](BENCHMARKS.md) · [许可与致谢](NOTICE.md)

</div>

从一张 RGB 图像中定位番茄，判断每颗果实是**半成熟、成熟还是未成熟**。基于 YOLOv5 v5.0，提供 4 份可直接推理的权重和 8 份网络配置。

| [D30 · 多色果实](examples/D30.jpg) | [D31 · 枝茎遮挡](examples/D31.jpg) | [D35 · 温室背景](examples/D35.jpg) |
|:---:|:---:|:---:|
| ![D30 · Lite + BiFPN](docs/D30.jpg) | ![D31 · Lite + BiFPN](docs/D31.jpg) | ![D35 · Lite + BiFPN](docs/D35.jpg) |
| 成熟 × 1 · 未成熟 × 2 | 半成熟 × 1 · 未成熟 × 3 | 成熟 × 3 · 未成熟 × 15 |

以上为 **Lite + BiFPN** 在 CPU 上的检测结果，置信度阈值为 0.25。点击列标题可查看输入图。表中数量为检测框数，未做人工校正。D35 的 18 个框包含前景的 3 个成熟果实和 15 个未成熟预测，后者集中在背景和画面边缘，可能存在重复检测。

## 快速上手

在仓库根目录打开终端，激活独立的虚拟环境。仓库已包含 4 份权重和 3 张示例图，可直接用 CPU 运行。

**按自己的设备选环境。** 新建环境可从 Python 3.10–3.12 中选一个与依赖兼容的版本。使用 venv 或 Conda 均可。已有其他项目依赖新版 PyTorch 时，请为本项目另建环境。

- **CPU** 无需 CUDA。按下方命令安装依赖并推理。
- **NVIDIA GPU** 根据显卡驱动和操作系统，从 [PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/)选择配套的 torch 与 torchvision，先安装，再执行下方命令并把 `--device cpu` 改成 `--device 0`。
- **版本选择** 参考 [torchvision 兼容表](https://github.com/pytorch/vision#installation)。例如 PyTorch 2.5.x 搭配 torchvision 0.20.x。此组合仅供选型，未在本项目上实测。

```bash
python -m pip install -r requirements.txt
python detect.py --weights weights/lite_bifpn.pt --source examples --device cpu --img-size 640 --conf-thres 0.25
```

首次运行的结果保存在 `runs/detect/exp/`，后续运行会自动编号。将 `--source` 换成自己的图片或文件夹即可测试。只加载可信的权重和数据缓存。

<details>
<summary>为什么依赖有版本范围？实验环境是什么？</summary>

随附的 `.pt` 文件保存了完整模型对象。[PyTorch 2.6 改变了加载默认值](https://docs.pytorch.org/docs/main/notes/serialization.html#torch-load-with-weights-only-true)，因此当前安装清单将 PyTorch 限定在 2.2 至 2.5 系列。依赖范围用于选择安装组合，未逐一验证所有平台和版本。

本项目实测使用 Windows、Python 3.12.7、PyTorch 2.2.2 和 torchvision 0.17.2。GPU 测速使用 RTX 4060 和 CUDA 12.1。这些是实验条件。若需对照具体包版本，可查看[实测环境清单](constraints-reference.txt)，正常安装无需指定此文件。

</details>

## 模型与权重

追求速度可先试 **Lite**，关注模型体积可先试 **Lite + BiFPN**。与基线相比，Lite 的中位延迟下降了 26.0%，Lite + BiFPN 的参数量减少了 69.6%。后者的 mAP50–95 比基线低 2.73 个百分点。

| 模型配置 | 权重 | 参数量 | GFLOPs | mAP50 | mAP50–95 | 延迟 |
|---|---:|---:|---:|---:|---:|---:|
| [YOLOv5s](models/baseline.yaml) | [14.39 MB](weights/baseline.pt) | 7.07 M | 16.49 | 94.89% | **82.83%** | 5.900 ms |
| [Full](models/full.yaml) | [9.04 MB](weights/full.pt) | 4.41 M | 12.06 | **95.12%** | 81.83% | 6.501 ms |
| [Lite](models/lite.yaml)¹ | [5.47 MB](weights/lite.pt) | 2.64 M | 11.32 | 94.92% | 80.79% | **4.365 ms** |
| [Lite + BiFPN](models/lite_bifpn.yaml) | [**4.49 MB**](weights/lite_bifpn.pt) | **2.15 M** | **8.91** | 94.26% | 80.10% | 5.276 ms |

¹ Lite 取自提前停止训练的第 57 轮。其余模型均为 50 轮内的最佳权重。批量和学习率计划有差异，表中为各权重实测表现。

精度来自同一组 784 张私有验证图。延迟为 RTX 4060 上 FP16、640 × 640、batch 1 的前向计算与 NMS 中位耗时，不含预处理和数据传输。[完整实验条件](BENCHMARKS.md) · [权重 SHA-256](weights/SHA256SUMS)

![Latency and validation accuracy of four tomato detectors](docs/performance.svg)

## 模型设计

- **Lite** 缩短 P3、P4 的 C3 模块，限制 P5 通道数为 256，使用自顶向下的特征金字塔。
- **Lite + BiFPN** 在三个尺度统一使用 96 通道，通过 4 个[加权融合节点](models/vision.py)双向传递特征，再用深度可分离卷积处理。
- **Full** 在 YOLOv5s 骨干上加入 EMA 多尺度注意力，使用 128 通道 BiFPN 和 [WIoU v3](utils/wise_iou.py) 边界框损失。
- [其他四种配置](BENCHMARKS.md)分别用于研究 EMA、BiFPN、WIoU 和 EMA + BiFPN。它们仅通过结构和流程测试，未提供正式训练权重。

## 在自己的数据上训练

参照 [tomato.yaml](data/tomato.yaml)，在 `datasets/tomato/` 下建立 `images/train/`、`images/val/`、`labels/train/` 和 `labels/val/`。每幅图像配一个同名的 .txt 文件，每行一个目标。

```text
class_id x_center y_center width height
```

坐标和宽高均归一化到 0–1。类别编号为 0 半成熟、1 成熟、2 未成熟。同一植株或连拍序列尽量放在同一集合。以下命令从随机初始化开始训练 50 轮。

```bash
python train.py --cfg models/lite_bifpn.yaml --data data/tomato.yaml --epochs 50 --batch-size 8 --workers 2 --img-size 640 640 --noautoanchor --seed 1 --device 0 --name lite_bifpn
```

实验使用 YOLOv5s 骨干迁移初始化。若已准备可信的 YOLOv5 v5.0 预训练文件，可追加 `--weights weights/yolov5s.pt --backbone-only`。该通用预训练文件需另外准备。

## 验证和测速

第一条命令需要自己的验证集和标注。第二条用三张示例图检查四个模型的测速流程，正式测速请换用有代表性的图像目录。

```bash
python test.py --data data/tomato.yaml --weights weights/lite_bifpn.pt --batch-size 8 --img-size 640 --verbose
python benchmark.py --weights weights/baseline.pt weights/full.pt weights/lite.pt weights/lite_bifpn.pt --images examples --device cpu
```

<details>
<summary>无数据集自检</summary>

```bash
python benchmark.py
python -m pytest -q tests
python tests/smoke.py
```

依次检查 8 个模型的结构、梯度和损失函数，再用临时随机输入检查训练、验证和推理流程。

</details>

## 数据与许可

三张示例图仅用于演示推理。完整数据集、标注、划分清单及机器人控制代码不随仓库发布。三张示例图无法复现验证集精度，检测速度也不代表实际采摘速度。

基于 [Ultralytics YOLOv5 v5.0](https://github.com/ultralytics/yolov5/tree/v5.0) · [GPL-3.0](LICENSE) · [修改说明与参考文献](NOTICE.md)
