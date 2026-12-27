
from pathlib import Path
from collections import defaultdict, Counter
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
                        (split, image)
                    )

hash_groups = defaultdict(list)

for group in size_groups.values():
    if len(group) < 2:
        continue

    for split, image in group:
        digest = hashlib.md5(image.read_bytes()).hexdigest()
        hash_groups[digest].append((split, image))

split_counts = Counter()
cross_split = 0

for files in hash_groups.values():
    if len(files) < 2:
        continue

    splits = sorted(set(split for split, image in files))
    key = " + ".join(splits)
    split_counts[key] += 1

    if len(splits) > 1:
        cross_split += 1

print("\nDUPLICATE SPLIT REPORT")
print("=" * 45)

for split, count in sorted(split_counts.items()):
    print(f"{split}: {count}")

print("\nTotal duplicate groups:", sum(split_counts.values()))
print("Groups crossing splits:", cross_split)
