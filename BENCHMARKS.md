# Architecture and measurement notes

[English overview](README.md) · [中文说明](README.zh-CN.md)

## Eight configurations

All models have three detection scales at strides 8, 16 and 32. Counts use the unfused network for three classes. Compute is estimated at 640 × 640 with twice the MACs reported by THOP. Some attention and elementwise operations are omitted by this estimator.

| Configuration | Backbone | Fusion | Regression | Parameters | GFLOPs |
|---|---|---|---|---:|---:|
| [baseline](models/baseline.yaml) | YOLOv5s | PAN | CIoU | 7,068,936 | 16.494 |
| [ema](models/ema.yaml) | YOLOv5s + EMA | PAN | CIoU | 7,072,232 | 16.731 |
| [bifpn](models/bifpn.yaml) | YOLOv5s | BiFPN 128 | CIoU | 4,409,617 | 11.826 |
| [wiou](models/wiou.yaml) | YOLOv5s | PAN | WIoU v3 | 7,068,936 | 16.494 |
| [ema_bifpn](models/ema_bifpn.yaml) | YOLOv5s + EMA | BiFPN 128 | CIoU | 4,412,913 | 12.063 |
| [full](models/full.yaml) | YOLOv5s + EMA | BiFPN 128 | WIoU v3 | 4,412,913 | 12.063 |
| [lite](models/lite.yaml) | Lite | Top-down FPN | CIoU | 2,643,720 | 11.315 |
| [lite_bifpn](models/lite_bifpn.yaml) | Lite | BiFPN 96 | CIoU | 2,149,073 | 8.909 |

EMA here is Efficient Multi-Scale Attention, separate from the moving average of model weights. WIoU v3 applies to the regression loss only. Objectness targets retain CIoU. The four intermediate variants have architecture tests only.

## Reported measurements

The four evaluated models were trained with seed 1, fixed anchors, and matching backbone tensors initialized from YOLOv5s. The training histories differ.

| Model | Training batch | Checkpoint and schedule |
|---|---:|---|
| Baseline | 4 | Best of 50, resumed after epoch 36 with a shortened cosine schedule |
| Full | 4 | Best of 50, matched the shortened baseline schedule |
| Lite | 8 | Epoch 57 from an interrupted 100-epoch schedule, exploratory only |
| Lite + BiFPN | 8 | Best of 50, standard 50-epoch cosine schedule |

Accuracy was measured with the same 784 validation images at batch 8. The validation split was also used to select checkpoints. No independent test set or repeated-seed estimates are reported. The four evaluated checkpoints are included. The full validation split and its annotations are private. The three example images cannot reproduce these metrics.

| Model | Precision | Recall | mAP50 | mAP50–95 | Forward P50 | Forward + NMS P50 | Forward + NMS P95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 89.86% | 89.15% | 94.89% | 82.83% | 4.914 ms | 5.900 ms | 8.388 ms |
| Full | 89.19% | 90.44% | 95.12% | 81.83% | 5.494 ms | 6.501 ms | 8.611 ms |
| Lite | 88.76% | 88.90% | 94.92% | 80.79% | 3.189 ms | 4.365 ms | 6.005 ms |
| Lite + BiFPN | 87.89% | 88.56% | 94.26% | 80.10% | 4.129 ms | 5.276 ms | 7.565 ms |

## Checking the examples

The four checkpoints were run on the same three images with PyTorch 2.2.2 on CPU. The 2048 × 1536 images were resized to 640 × 480 (width × height). The confidence threshold was 0.25 and class-aware NMS used IoU 0.45. The table reports detections by class after NMS.

| Checkpoint | [D30](examples/D30.jpg) | [D31](examples/D31.jpg) | [D35](examples/D35.jpg) |
|---|---|---|---|
| [YOLOv5s](weights/baseline.pt) | Half-ripe × 1 · Ripe × 1 · Unripe × 2 | Half-ripe × 1 · Unripe × 3 | Half-ripe × 2 · Ripe × 3 · Unripe × 12 |
| [Full](weights/full.pt) | Half-ripe × 1 · Unripe × 2 | Half-ripe × 1 · Unripe × 3 | Half-ripe × 3 · Ripe × 3 · Unripe × 12 |
| [Lite](weights/lite.pt) | Half-ripe × 1 · Ripe × 1 · Unripe × 2 | Half-ripe × 1 · Unripe × 3 | Ripe × 3 · Unripe × 11 |
| [Lite + BiFPN](weights/lite_bifpn.pt) | Ripe × 1 · Unripe × 2 | Half-ripe × 1 · Unripe × 3 | Ripe × 3 · Unripe × 15 |

These examples have no distributed ground-truth labels. Counts may include overlapping detections or background fruit. The README shows the Lite + BiFPN outputs. The packaged Lite file contains the FP16 moving-average weights from epoch 57 used for the comparison.

## Timing on a local device

Run [benchmark.py](benchmark.py) with local weights and images to repeat the method. The reported run used an NVIDIA RTX 4060 with PyTorch 2.2.2, CUDA 12.1 and FP16. Convolution and batch normalization were fused. All inputs were resized with padding to 640 × 640 and transferred to the GPU before timing.

The benchmark warmed up each model with the same 32 images. Eight rounds with rotated model order gave 256 measurements per model per mode. A device synchronization ended each measurement. P50 and P95 are the median and 95th percentile. NMS used confidence 0.25 and IoU 0.45. This excludes image loading, preprocessing, host-to-device transfer, rendering and robot control.

For a controlled comparison, retrain on a common split with the same initialization policy, batch size, learning-rate schedule and 50-epoch budget. Evaluate on independent capture sequences and repeat across multiple seeds.
