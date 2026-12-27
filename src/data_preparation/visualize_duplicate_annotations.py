
from pathlib import Path
from collections import defaultdict
import hashlib
import yaml
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.patches as patches

RAW = Path("datasets/raw")
groups = defaultdict(list)

print("Scanning datasets...")

for dataset in RAW.iterdir():
    yaml_path = dataset / "data.yaml"
    if not yaml_path.exists():
        continue

    with open(yaml_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    names = config["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]

    for split in ["train", "valid", "test"]:
        folder = dataset / split / "images"

        if not folder.exists():
            continue

        for image in folder.iterdir():
            if not image.is_file():
                continue

            digest = hashlib.md5(image.read_bytes()).hexdigest()
            label = dataset / split / "labels" / (image.stem + ".txt")

            groups[digest].append({
                "image": image,
                "label": label,
                "split": split,
                "names": names
            })

shown = 0

for digest, files in groups.items():
    if len(files) < 2:
        continue

    contents = []
    for item in files:
        if item["label"].exists():
            contents.append(
                item["label"].read_text(encoding="utf-8").strip()
            )
        else:
            contents.append(None)

    if len(set(contents)) <= 1:
        continue

    samples = files[:2]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, item in zip(axes, samples):
        img = mpimg.imread(item["image"])
        ax.imshow(img)

        h, w = img.shape[:2]

        ax.set_title(
            f'{item["split"]}: {item["image"].name[:25]}'
        )

        if item["label"].exists():
            for line in item["label"].read_text(
                encoding="utf-8"
            ).splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue

                cls = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:])

                x = (xc - bw / 2) * w
                y = (yc - bh / 2) * h

                rect = patches.Rectangle(
                    (x, y), bw * w, bh * h,
                    linewidth=2, edgecolor="red",
                    facecolor="none"
                )
                ax.add_patch(rect)

                name = (
                    item["names"][cls]
                    if 0 <= cls < len(item["names"])
                    else f"class_{cls}"
                )

                ax.text(
                    x, max(0, y - 5), name,
                    color="yellow", fontsize=9,
                    backgroundcolor="black"
                )

        ax.axis("off")

    fig.suptitle(f"Conflicting annotation group {shown + 1}")
    fig.tight_layout()
    fig.savefig(f"annotation_conflict_{shown + 1}.png")
    plt.close(fig)

    shown += 1
    if shown >= 10:
        break

print("Created", shown, "annotation comparisons.")
