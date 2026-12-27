
from pathlib import Path
from collections import defaultdict
import hashlib

RAW = Path("datasets/raw")

# Collect image files
images = []

for dataset in RAW.iterdir():
    if not dataset.is_dir():
        continue

    for split in ["train", "valid", "test"]:
        folder = dataset / split / "images"

        if folder.exists():
            images.extend(
                f for f in folder.iterdir()
                if f.is_file()
            )

print("Total images found:", len(images))

# Group by file size first
size_groups = defaultdict(list)

for image in images:
    size_groups[image.stat().st_size].append(image)

candidates = [
    file
    for group in size_groups.values()
    if len(group) > 1
    for file in group
]

print("Images needing comparison:", len(candidates))

# Hash only candidate files
hash_groups = defaultdict(list)

for index, file in enumerate(candidates, 1):
    digest = hashlib.md5(file.read_bytes()).hexdigest()
    hash_groups[digest].append(file)

    if index % 500 == 0:
        print(f"Checked {index}/{len(candidates)}")

print("\nEXACT DUPLICATE REPORT")
print("=" * 50)

groups = 0
extra_copies = 0

for files in hash_groups.values():
    if len(files) > 1:
        groups += 1
        extra_copies += len(files) - 1

        print("\nDuplicate group:")
        for file in files:
            print(file)

print("\nDuplicate groups:", groups)
print("Extra duplicate copies:", extra_copies)
print("CHECK COMPLETED")
