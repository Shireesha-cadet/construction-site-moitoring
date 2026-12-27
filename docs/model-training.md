## YOLO-World model

The first detector was trained from `yolov8s-worldv2.pt` using Ultralytics 8.4.262
on a Tesla T4 GPU. The prepared dataset contains 18 classes.

Training configuration:
- Epochs: 30
- Image size: 640
- Batch size: 4
- Optimizer: AdamW
- Device: CUDA device 0
- Workers: 2
- Early-stopping patience: 10

Reported held-out test metrics:
- Precision: 72.2%
- Recall: 65.6%
- mAP@50: 68.0%
- mAP@50–95: 43.6%

The test evaluation reported 4,525 readable images and 12,924 instances;
one corrupt image was ignored. These metrics are the recorded run results,
not a guarantee of performance on every construction video.

Tracking, zone analytics, equipment idle-time analysis, and vehicle dwell-time
analysis are planned work and are not implemented by these source files.
