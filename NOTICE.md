# Source and changes

This source distribution is based on [Ultralytics YOLOv5 v5.0](https://github.com/ultralytics/yolov5/tree/v5.0). Credit for the original detector and training utilities belongs to Ultralytics and the YOLOv5 contributors. The accompanying [GNU General Public License, version 3](LICENSE) applies to this distribution. Existing upstream notices are retained.

## Changes released on 2026-12-24

- Added tomato-specific three-class configurations, Lite backbone and neck variants, grouped EMA attention, normalized bidirectional fusion and WIoU v3 regression.
- Adapted network parsing, loss computation, training, evaluation and detection for the configurations in this repository.
- Added local structure profiling, synchronized latency measurement and dataset-free tests. Removed hosted experiment logging, automatic checkpoint and dataset retrieval, and machine-specific launchers from the release.
- Included the four evaluated vision checkpoints and three demonstration images with corresponding detection previews. The full dataset, annotations and split lists are excluded. Updated class colors and label placement in the detection display.

## Method references

- Tan, Pang and Le. [EfficientDet: Scalable and Efficient Object Detection](https://openaccess.thecvf.com/content_CVPR_2020/html/Tan_EfficientDet_Scalable_and_Efficient_Object_Detection_CVPR_2020_paper.html), CVPR 2020.
- Ouyang et al. [Efficient Multi-Scale Attention Module with Cross-Spatial Learning](https://arxiv.org/abs/2305.13563), 2023.
- Tong et al. [Wise-IoU: Bounding Box Regression Loss with Dynamic Focusing Mechanism](https://arxiv.org/abs/2301.10051), 2023.
