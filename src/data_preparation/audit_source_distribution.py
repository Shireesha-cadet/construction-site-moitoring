
from pathlib import Path
from collections import Counter
import yaml

RAW = Path("datasets/raw")

for dataset in sorted(RAW.iterdir()):

    yaml_file = dataset / "data.yaml"

    if not dataset.is_dir() or not yaml_file.exists():
        continue

    with open(yaml_file, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    names = config["names"]

    if isinstance(names, dict):
        names = [
            names[k] for k in sorted(names, key=lambda x: int(x))
        ]

    print("\n" + "=" * 65)
    print("DATASET:", dataset.name)
    print("=" * 65)

    for split in ["train", "valid", "test"]:

        image_dir = dataset / split / "images"
        label_dir = dataset / split / "labels"

        if not image_dir.exists():
            continue

        counts = Counter()
        missing = 0
        invalid = 0
        image_count = 0

        for image in image_dir.iterdir():

            if not image.is_file():
                continue

            image_count += 1
            label = label_dir / (image.stem + ".txt")

            if not label.exists():
                missing += 1
                continue

            try:
                for line in label.read_text(
                    encoding="utf-8"
                ).splitlines():

                    if line.strip():
                        class_id = int(line.split()[0])

                        if 0 <= class_id < len(names):
                            counts[class_id] += 1
                        else:
                            invalid += 1

            except Exception:
                invalid += 1

        print(f"\n{split.upper()}")
        print("Images:", image_count)
        print("Missing labels:", missing)
        print("Invalid labels:", invalid)

        for class_id, name in enumerate(names):
            print(f"{name:22} {counts[class_id]}")

