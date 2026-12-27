"""Run YOLO-World predictions on an image or video."""
import argparse
from ultralytics import YOLOWorld

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True, help="Path to best.pt")
    parser.add_argument("--source", required=True, help="Image or video path")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", default="runs/predict")
    parser.add_argument("--name", default="construction_site")
    args = parser.parse_args()

    model = YOLOWorld(args.weights)
    model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        save=True,
        project=args.project,
        name=args.name,
    )

if __name__ == "__main__":
    main()
