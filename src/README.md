# Source code

- `training/train.py`: trains YOLO-World using the prepared dataset YAML.
- `evaluation/evaluate.py`: evaluates a checkpoint on `val` or `test`.
- `detection/predict.py`: runs inference on an image or video and saves annotated output.

The scripts use the training settings recorded in the Kaggle notebook: 30 epochs,
640 image size, batch size 4, device 0, 2 workers, AdamW, and patience 10.
The prediction script supports video files, but object tracking and productivity
analytics are not implemented yet.
