"""Train YOLO-World on the prepared construction-site dataset."""
import argparse
from pathlib import Path
from ultralytics import YOLOWorld

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to dataset YAML")
    parser.add_argument("--weights", default="yolov8s-worldv2.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--project", default="runs/yoloworld")
    parser.add_argument("--name", default="full_training")
    args = parser.parse_args()

    model = YOLOWorld(args.weights)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        patience=10,
        save=True,
        save_period=1,
        plots=True,
    )

if __name__ == "__main__":
    main()
