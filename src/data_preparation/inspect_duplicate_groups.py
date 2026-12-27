
from pathlib import Path
from collections import defaultdict
import hashlib

RAW = Path("datasets/raw")
MAX_EXAMPLES = 10

size_groups = defaultdict(list)

for dataset in RAW.iterdir():
    if not dataset.is_dir():
        continue

    for split in ["train", "valid", "test"]:
        folder = dataset / split / "images"

        if folder.exists():
            for image in folder.iterdir():
                if image.is_file():
                    size_groups[image.stat().st_size].append(
                        (dataset.name, split, image)
                    )

hash_groups = defaultdict(list)

for group in size_groups.values():
    if len(group) < 2:
        continue

    for dataset, split, image in group:
        digest = hashlib.md5(image.read_bytes()).hexdigest()
        hash_groups[digest].append((dataset, split, image))

shown = 0

for digest, files in hash_groups.items():
    if len(files) < 2:
        continue

    labels = []

    for dataset, split, image in files:
        label_path = image.parent.parent / "labels" / (image.stem + ".txt")
        content = label_path.read_text(encoding="utf-8").strip()
        labels.append(content)

    if len(set(labels)) > 1:
        shown += 1

        print("\n" + "=" * 70)
        print("CONFLICTING DUPLICATE GROUP:", shown)

        for dataset, split, image in files:
            label_path = image.parent.parent / "labels" / (image.stem + ".txt")

            print("\nDataset:", dataset)
            print("Split:", split)
            print("Image:", image.name)
            print("Label:", label_path.read_text(encoding="utf-8").strip())

        if shown >= MAX_EXAMPLES:
            break

print("\nExamples displayed:", shown)
