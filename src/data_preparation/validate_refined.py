
from pathlib import Path
from collections import Counter
import yaml

DATASET = Path("datasets/merged_stratified")
SPLITS = ["train", "valid", "test"]


def main():
    config_path = DATASET / "data.yaml"

    if not config_path.exists():
        raise FileNotFoundError("data.yaml not found")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    classes = config["names"]
    class_count = len(classes)

    print("REFINED DATASET VALIDATION")
    print("=" * 55)
    print("Classes:", class_count)

    total_images = 0
    total_annotations = 0
    errors = []

    for split in SPLITS:
        image_dir = DATASET / split / "images"
        label_dir = DATASET / split / "labels"

        images = [p for p in image_dir.iterdir() if p.is_file()]
        labels = list(label_dir.glob("*.txt"))

        image_stems = {p.stem for p in images}
        label_stems = {p.stem for p in labels}

        missing = image_stems - label_stems
        extra = label_stems - image_stems

        counts = Counter()
        annotation_count = 0

        for label in labels:
            for line_no, line in enumerate(
                label.read_text(encoding="utf-8").splitlines(), 1
            ):
                if not line.strip():
                    continue

                parts = line.split()

                if len(parts) != 5:
                    errors.append(f"{label}: line {line_no}: expected 5 values")
                    continue

                try:
                    class_id = int(parts[0])
                    x, y, w, h = map(float, parts[1:])
                except ValueError:
                    errors.append(f"{label}: line {line_no}: invalid values")
                    continue

                if not 0 <= class_id < class_count:
                    errors.append(f"{label}: invalid class ID {class_id}")
                    continue

                if not all(0 <= v <= 1 for v in (x, y, w, h)):
                    errors.append(f"{label}: coordinates outside 0-1")
                    continue

                if w <= 0 or h <= 0:
                    errors.append(f"{label}: invalid box width/height")
                    continue

                counts[class_id] += 1
                annotation_count += 1

        print(f"\n{split.upper()}")
        print("Images:", len(images))
        print("Labels:", len(labels))
        print("Missing labels:", len(missing))
        print("Extra labels:", len(extra))
        print("Annotations:", annotation_count)

        if missing:
            errors.append(f"{split}: {len(missing)} missing labels")

        if extra:
            errors.append(f"{split}: {len(extra)} extra labels")

        total_images += len(images)
        total_annotations += annotation_count

    print("\nTOTAL IMAGES:", total_images)
    print("TOTAL VALID ANNOTATIONS:", total_annotations)

    if errors:
        print("\nVALIDATION FAILED")
        for error in errors[:30]:
            print(error)
        print("Total errors:", len(errors))
    else:
        print("\nVALIDATION PASSED")


if __name__ == "__main__":
    main()
