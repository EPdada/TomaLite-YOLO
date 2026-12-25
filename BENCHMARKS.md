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

All four runs used the same 3,142 training images, 784 validation images, 640-pixel input size, batch size 8, two workers and seed 1. Matching backbone tensors were initialized from YOLOv5s. Each run used SGD, a shared cosine schedule following the original 100-epoch curve through epoch 42 and compressing the remaining decay into the final 8 epochs, fixed anchors and the same augmentation settings.

The best checkpoint maximizes 0.1 × mAP50 + 0.9 × mAP50–95. Each distributed checkpoint was evaluated again at batch size 8 on the same validation split used for selection. These single-seed results do not estimate independent test accuracy. The three examples cannot reproduce validation metrics.

| Model | Precision | Recall | mAP50 | mAP50–95 | Forward P50 | Forward + NMS P50 | Forward + NMS P95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOv5s | 87.84% | 92.19% | 95.23% | 83.11% | 11.011 ms | 12.894 ms | 14.092 ms |
| Full | 89.94% | 89.67% | 95.15% | 81.55% | 12.197 ms | 13.920 ms | 15.295 ms |
| Lite | 88.46% | 88.95% | 94.94% | 80.48% | 7.450 ms | 9.193 ms | 9.841 ms |
| Lite + BiFPN | 84.95% | 90.83% | 93.85% | 79.87% | 9.399 ms | 11.204 ms | 12.035 ms |

## Learning progress

Rounded validation scores at the indicated epochs, before best-checkpoint selection.

| Model | Epoch 50 map50 | Epoch 50 map50–95 |
| --- | ---: | ---: |
| YOLOv5s | 95.22% | 83.13% |
| Full | 95.18% | 81.49% |
| Lite | 94.94% | 80.44% |
| Lite + BiFPN | 93.84% | 79.88% |

## Checking the examples

CPU detections after class-aware NMS at confidence 0.25 and IoU 0.45. Counts can include false positives and background fruit.

| Model | D30 | D31 | D35 |
|---|---|---|---|
| YOLOv5s | Half-ripe × 2 · Unripe × 2 | Half-ripe × 1 · Unripe × 3 | Half-ripe × 2 · Ripe × 3 · Unripe × 12 |
| Full | Half-ripe × 1 · Unripe × 2 | Half-ripe × 1 · Unripe × 4 | Half-ripe × 3 · Ripe × 3 · Unripe × 16 |
| Lite | Half-ripe × 1 · Unripe × 2 | Unripe × 4 | Half-ripe × 1 · Ripe × 3 · Unripe × 13 |
| Lite + BiFPN | Half-ripe × 1 · Ripe × 1 · Unripe × 2 | Half-ripe × 1 · Unripe × 3 | Half-ripe × 1 · Ripe × 3 · Unripe × 14 |

## Timing on a local device

Run [benchmark.py](benchmark.py) with local weights and images to repeat the method. The reported run used an NVIDIA RTX 4060 with PyTorch 2.2.2, CUDA 12.1 and FP16. Convolution and batch normalization were fused. All inputs were resized with padding to 640 × 640 and transferred to the GPU before timing.

The benchmark warmed up each model with the same 32 images. Eight rounds with rotated model order gave 256 measurements per model per mode. A device synchronization ended each measurement. P50 and P95 are the median and 95th percentile. NMS used confidence 0.25 and IoU 0.45. This excludes image loading, preprocessing, host-to-device transfer, rendering and robot control.

The timing inputs were 32 evenly spaced images from the validation list.
