
from pathlib import Path
from collections import defaultdict
import hashlib

RAW = Path("datasets/raw")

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

duplicate_groups = 0
same_labels = 0
different_labels = 0
missing_labels = 0
cross_split_groups = 0

for files in hash_groups.values():
    if len(files) < 2:
        continue

    duplicate_groups += 1

    labels = []
    splits = set()

    for dataset, split, image in files:
        splits.add(split)
        label = image.parent.parent / "labels" / (image.stem + ".txt")

        if not label.exists():
            labels.append(None)
        else:
            lines = sorted(
                line.strip()
                for line in label.read_text(
                    encoding="utf-8"
                ).splitlines()
                if line.strip()
            )
            labels.append(lines)

    if len(splits) > 1:
        cross_split_groups += 1

    if any(label is None for label in labels):
        missing_labels += 1
    elif all(label == labels[0] for label in labels):
        same_labels += 1
    else:
        different_labels += 1

print("\nDUPLICATE LABEL AUDIT")
print("=" * 45)
print("Duplicate groups:", duplicate_groups)
print("Groups with identical labels:", same_labels)
print("Groups with different labels:", different_labels)
print("Groups with missing labels:", missing_labels)
print("Groups across different splits:", cross_split_groups)
