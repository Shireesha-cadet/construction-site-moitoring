
from pathlib import Path
from collections import defaultdict
import hashlib
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

RAW = Path("datasets/raw")
groups = defaultdict(list)

print("Scanning duplicate images...")

for dataset in RAW.iterdir():
    if not dataset.is_dir():
        continue

    for split in ["train", "valid", "test"]:
        folder = dataset / split / "images"

        if not folder.exists():
            continue

        for image in folder.iterdir():
            if image.is_file():
                digest = hashlib.md5(image.read_bytes()).hexdigest()
                groups[digest].append((split, image))

shown = 0

for digest, files in groups.items():
    if len(files) < 2:
        continue

    samples = files[:2]

    fig, axes = plt.subplots(
        1, len(samples), figsize=(12, 5), squeeze=False
    )

    for ax, (split, image) in zip(axes[0], samples):
        ax.imshow(mpimg.imread(image))
        ax.set_title(f"{split}: {image.name[:30]}")
        ax.axis("off")

    fig.suptitle(f"Duplicate group {shown + 1}")
    fig.tight_layout()
    fig.savefig(f"duplicate_sample_{shown + 1}.png")
    plt.close(fig)

    shown += 1

    if shown >= 10:
        break

print(f"Created {shown} comparison images.")
