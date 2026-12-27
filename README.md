# Construction Site Monitoring

An AI-based construction site monitoring project using computer vision to detect workers, personal protective equipment (PPE), and construction machinery.

## Project Overview

The project uses YOLO-World to detect construction-site objects in images and videos.

The broader goal is to develop a system for:
- Worker and PPE detection.
- Construction equipment and vehicle detection.
- Object tracking.
- Zone-wise resource monitoring.
- Equipment utilization and productivity analysis.

**Current implementation:** Dataset preparation, YOLO-World training, model evaluation, and image/video inference. Tracking and productivity analytics are planned extensions.

## Technology Stack

- Python
- YOLO-World
- Ultralytics
- PyTorch
- OpenCV
- PyYAML

## Dataset

The prepared dataset contains 45,257 images and 18 classes.

| Split | Images |
|---|---:|
| Training | 31,679 |
| Validation | 9,052 |
| Testing | 4,526 |
| Total | 45,257 |

The dataset is stored separately and is not included in this repository.

## Model Training

- Model: YOLOv8s-World v2
- Epochs: 30
- Image size: 640
- Batch size: 4
- Optimizer: AdamW
- GPU: NVIDIA Tesla T4
- Workers: 2
- Ultralytics: 8.4.262

Trained weights: `models/yoloworld/best.pt`

## Test Results

| Metric | Result |
|---|---:|
| Precision | 72.2% |
| Recall | 65.6% |
| mAP@50 | 68.0% |
| mAP@50-95 | 43.6% |

Evaluation processed 4,525 readable images and 12,924 instances. One corrupt image was ignored.

## Results

- `results/yoloworld/metrics/` — Test metrics.
- `results/yoloworld/plots/` — Evaluation curves and confusion matrices.
- `results/yoloworld/predictions/` — Prediction examples.

## Project Structure

```text
Construction-Site-Monitoring/
├── configs/
├── datasets/                 # Dataset downloaded separately
├── models/yoloworld/         # Trained model
├── notebooks/
├── results/yoloworld/
│   ├── metrics/
│   ├── plots/
│   └── predictions/
├── src/
│   ├── data_preparation/
│   ├── training/
│   ├── evaluation/
│   └── detection/
├── requirements.txt
├── README.md
└── .gitignore
```

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the prepared dataset separately and place it under `datasets/merged_stratified/`.

Check `configs/data.yaml` before training.

## Development Status

| Component | Status |
|---|---|
| Dataset preparation | Completed |
| YOLO-World training | Completed |
| Test evaluation | Completed |
| Image inference | Tested |
| Video inference | Script supports it; further testing needed |
| Object tracking | Planned |
| Zone-wise analytics | Planned |
| Equipment idle-time analysis | Planned |
| Vehicle dwell-time analysis | Planned |

## Future Work

- Compare YOLO-World with other detection models.
- Implement object tracking.
- Develop zone-wise resource monitoring.
- Analyze equipment utilization.
- Build a productivity analytics dashboard.