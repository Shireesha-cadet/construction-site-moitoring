
from pathlib import Path
from collections import Counter
import yaml

ROOT = Path("datasets/merged_refined")

with open(ROOT / "data.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

names = config["names"]

for split in ["train", "valid", "test"]:
    counts = Counter()

    label_dir = ROOT / split / "labels"

    for file in label_dir.glob("*.txt"):
        for line in file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                class_id = int(line.split()[0])
                counts[class_id] += 1

    print(f"\n{'=' * 45}")
    print(split.upper(), "CLASS DISTRIBUTION")
    print("=" * 45)

    for class_id, name in enumerate(names):
        print(f"{class_id:2} | {name:20} | {counts[class_id]}")

    print("Total annotations:", sum(counts.values()))
