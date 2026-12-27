
from pathlib import Path
from collections import Counter

PROJECT_DIR = Path(__file__).parent
RAW_DIR = PROJECT_DIR / "datasets" / "raw"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for dataset in RAW_DIR.iterdir():
    if not dataset.is_dir():
        continue

    print("\n" + "=" * 65)
    print("DATASET:", dataset.name)
    print("=" * 65)

    for split in ["train", "valid", "test"]:
        image_dir = dataset / split / "images"
        label_dir = dataset / split / "labels"

        print(f"\n{split.upper()}")

        if not image_dir.exists():
            print("Image folder not found")
            continue

        images = [
            p for p in image_dir.iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        ]

        labels = list(label_dir.glob("*.txt")) if label_dir.exists() else []

        class_counts = Counter()
        unreadable = []
        invalid_lines = 0

        for label in labels:
            try:
                content = label.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                unreadable.append(label.name)
                continue

            for line in content.splitlines():
                parts = line.split()

                if len(parts) < 5:
                    invalid_lines += 1
                    continue

                try:
                    class_id = int(parts[0])
                    class_counts[class_id] += 1
                except ValueError:
                    invalid_lines += 1

        image_stems = {p.stem for p in images}
        label_stems = {p.stem for p in labels}

        missing_labels = image_stems - label_stems
        missing_images = label_stems - image_stems

        print("Images:", len(images))
        print("Label files:", len(labels))
        print("Object annotations:", sum(class_counts.values()))
        print("Class ID counts:", dict(sorted(class_counts.items())))
        print("Images without labels:", len(missing_labels))
        print("Labels without images:", len(missing_images))
        print("Unreadable label files:", len(unreadable))
        print("Invalid annotation lines:", invalid_lines)
