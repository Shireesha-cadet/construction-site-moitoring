
from pathlib import Path
from collections import Counter
import yaml

ROOT = Path("datasets/merged_clean")

with open(ROOT / "data.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

names = config["names"]
print("CLASSES:", len(names))

total = 0

for split in ["train", "valid", "test"]:
    image_dir = ROOT / split / "images"
    label_dir = ROOT / split / "labels"

    images = list(image_dir.glob("*"))
    labels = list(label_dir.glob("*.txt"))

    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}

    missing_labels = image_stems - label_stems
    extra_labels = label_stems - image_stems

    class_counts = Counter()
    annotations = 0

    for label in labels:
        for line in label.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue

            class_id = int(line.split()[0])
            class_counts[class_id] += 1
            annotations += 1

    print(f"\n{split.upper()}")
    print("Images:", len(images))
    print("Labels:", len(labels))
    print("Missing labels:", len(missing_labels))
    print("Extra labels:", len(extra_labels))
    print("Annotations:", annotations)

    total += len(images)

print("\nTOTAL IMAGES:", total)
print("VALIDATION FINISHED")
