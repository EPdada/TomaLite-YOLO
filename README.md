<div align="center">

# 🍅 TomaLite-YOLO

**Lightweight Tomato Ripeness Detection for Robotic Harvesting**

[简体中文](README.zh-CN.md) · [Quick start](#quick-start) · [Models and weights](#models-and-weights) · [Benchmarks](BENCHMARKS.md) · [Credits](NOTICE.md)

</div>

Detect tomatoes in a single RGB image and classify each fruit as **half-ripe, ripe or unripe**. This project builds on YOLOv5 v5.0 and includes four trained checkpoints and eight network configurations.

| [D30 · Mixed colors](examples/D30.jpg) | [D31 · Stem occlusion](examples/D31.jpg) | [D35 · Greenhouse background](examples/D35.jpg) |
|:---:|:---:|:---:|
| ![D30 · Lite + BiFPN](docs/D30.jpg) | ![D31 · Lite + BiFPN](docs/D31.jpg) | ![D35 · Lite + BiFPN](docs/D35.jpg) |
| Ripe × 1 · Unripe × 2 | Half-ripe × 1 · Unripe × 3 | Ripe × 3 · Unripe × 15 |

**Lite + BiFPN** predictions on CPU at a confidence threshold of 0.25. Select a column heading to view the input. Counts reflect model predictions after NMS, without manual corrections. On D35, the model finds three ripe tomatoes in the foreground. The 15 unripe predictions include background and edge detections, some of which may overlap.

## Quick start

Open a terminal at the repository root and activate an isolated environment. All four checkpoints and three example images are included. You can run inference on CPU.

**Choose an environment for your hardware.** For a new venv or Conda environment, start with a compatible Python version in the 3.10–3.12 range. Keep projects that depend on newer PyTorch releases in a separate environment.

- **CPU** requires no CUDA setup. Run the commands below.
- **NVIDIA GPU** users can select matching torch and torchvision builds for their OS and driver from the [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/). Install those first, then replace `--device cpu` with `--device 0` below.
- **Version selection** follows the [torchvision compatibility table](https://github.com/pytorch/vision#installation). PyTorch 2.5.x with torchvision 0.20.x is one candidate pairing. This project has not been tested on that pair.

```bash
python -m pip install -r requirements.txt
python detect.py --weights weights/lite_bifpn.pt --source examples --device cpu --img-size 640 --conf-thres 0.25
```

Open `runs/detect/exp/` after the first run. Later runs get numbered directories. Set `--source` to an image or directory of your own. Load only trusted checkpoints and dataset caches.

<details>
<summary>Dependency ranges and reference environment</summary>

The included `.pt` files store full model objects. [PyTorch changed its loading default in 2.6](https://docs.pytorch.org/docs/main/notes/serialization.html#torch-load-with-weights-only-true), so the current installation file targets PyTorch 2.2 through 2.5. These ranges guide package selection. We have not tested every platform or combination.

The recorded runs used Windows, Python 3.12.7, PyTorch 2.2.2 and torchvision 0.17.2. GPU timings used an RTX 4060 and CUDA 12.1. The [reference package list](constraints-reference.txt) records that setup and is optional for installation.

</details>

## Models and weights

Start with **Lite** for latency or **Lite + BiFPN** for a smaller model. Relative to the baseline, Lite reduced median latency by 26.0%. Lite + BiFPN used 69.6% fewer parameters, with a 2.73 percentage point drop in mAP50–95.

| Configuration | Weights | Params | GFLOPs | mAP50 | mAP50–95 | Latency |
|---|---:|---:|---:|---:|---:|---:|
| [YOLOv5s](models/baseline.yaml) | [14.39 MB](weights/baseline.pt) | 7.07 M | 16.49 | 94.89% | **82.83%** | 5.900 ms |
| [Full](models/full.yaml) | [9.04 MB](weights/full.pt) | 4.41 M | 12.06 | **95.12%** | 81.83% | 6.501 ms |
| [Lite](models/lite.yaml)¹ | [5.47 MB](weights/lite.pt) | 2.64 M | 11.32 | 94.92% | 80.79% | **4.365 ms** |
| [Lite + BiFPN](models/lite_bifpn.yaml) | [**4.49 MB**](weights/lite_bifpn.pt) | **2.15 M** | **8.91** | 94.26% | 80.10% | 5.276 ms |

¹ Lite uses epoch 57 of an interrupted run. The other checkpoints are the best within 50 epochs. Batch sizes and learning-rate schedules differ, so the table compares checkpoints rather than isolating architectural effects.

Accuracy uses the same 784 private validation images. Latency is median forward pass plus NMS on an RTX 4060 at FP16, 640 × 640, batch 1. It excludes preprocessing and transfers. [Full protocol](BENCHMARKS.md) · [SHA-256 checksums](weights/SHA256SUMS)

![Latency and validation accuracy of four tomato detectors](docs/performance.svg)

## Model design

- **Lite** shortens the C3 stages at P3 and P4, caps P5 at 256 channels and uses a top-down feature pyramid.
- **Lite + BiFPN** projects all three scales to 96 channels. Four [weighted fusion nodes](models/vision.py) combine features in both directions with depthwise separable convolutions.
- **Full** pairs a YOLOv5s backbone with efficient multi-scale attention, a 128-channel BiFPN and [WIoU v3](utils/wise_iou.py) box regression.
- [Four additional configurations](BENCHMARKS.md) isolate EMA, BiFPN, WIoU and EMA + BiFPN. These have architecture and smoke tests only, with no trained checkpoints distributed.

## Train on your own data

Follow [tomato.yaml](data/tomato.yaml). Under `datasets/tomato/`, create `images/train/`, `images/val/`, `labels/train/` and `labels/val/`. Pair each image with a .txt file of the same stem. Use one row per object.

```text
class_id x_center y_center width height
```

Normalize coordinates and sizes to 0–1. Class IDs are 0 half-ripe, 1 ripe and 2 unripe. Keep each plant or capture sequence within one split. This command trains from scratch for 50 epochs.

```bash
python train.py --cfg models/lite_bifpn.yaml --data data/tomato.yaml --epochs 50 --batch-size 8 --workers 2 --img-size 640 640 --noautoanchor --seed 1 --device 0 --name lite_bifpn
```

The experiments initialized matching backbone layers from YOLOv5s. For that setup, obtain a trusted YOLOv5 v5.0 checkpoint separately and append `--weights weights/yolov5s.pt --backbone-only`.

## Validation and timing

The first command requires your own validation images and labels. The second checks all four models on the three examples. For representative timing, replace the example directory with a larger set.

```bash
python test.py --data data/tomato.yaml --weights weights/lite_bifpn.pt --batch-size 8 --img-size 640 --verbose
python benchmark.py --weights weights/baseline.pt weights/full.pt weights/lite.pt weights/lite_bifpn.pt --images examples --device cpu
```

<details>
<summary>Dataset-free tests</summary>

```bash
python benchmark.py
python -m pytest -q tests
python tests/smoke.py
```

Profile all eight architectures, test gradients and loss behavior, then exercise training, validation and inference with temporary random inputs.

</details>

## Data and license

The three example inputs are for inference demonstrations. The full dataset, annotations, split lists and robot control code remain private. The examples cannot reproduce validation metrics, and detector latency does not measure harvesting speed.

Based on [Ultralytics YOLOv5 v5.0](https://github.com/ultralytics/yolov5/tree/v5.0) · [GPL-3.0](LICENSE) · [Modifications and references](NOTICE.md)
