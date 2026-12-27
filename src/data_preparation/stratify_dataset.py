
from pathlib import Path
from collections import Counter
import shutil

import numpy as np
import yaml
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

SOURCE = Path("datasets/merged_refined")
OUTPUT = Path("datasets/merged_stratified")

TRAIN_RATIO = 0.70
VALID_RATIO = 0.20
TEST_RATIO = 0.10

SEED = 42


def main():
    if not SOURCE.exists():
        raise FileNotFoundError("merged_refined dataset not found")

    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError(
            "merged_stratified already contains files. "
            "Inspect it before running again."
        )

    config = yaml.safe_load(
        (SOURCE / "data.yaml").read_text(encoding="utf-8")
    )
    classes = config["names"]
    class_count = len(classes)

    images = []
    labels = []

    print("READING DATASET...")

    for split in ["train", "valid", "test"]:
        image_dir = SOURCE / split / "images"
        label_dir = SOURCE / split / "labels"

        for image in image_dir.iterdir():
            if not image.is_file():
                continue

            label_path = label_dir / (image.stem + ".txt")

            if not label_path.exists():
                raise FileNotFoundError(label_path)

            present = np.zeros(class_count, dtype=int)

            for line in label_path.read_text(
                encoding="utf-8"
            ).splitlines():
                if not line.strip():
                    continue

                class_id = int(line.split()[0])

                if not 0 <= class_id < class_count:
                    raise ValueError(
                        f"Invalid class ID in {label_path}"
                    )

                present[class_id] = 1

            images.append((image, label_path))
            labels.append(present)

    X = np.arange(len(images))
    Y = np.array(labels)

    print("Total images:", len(images))
    print("Classes:", class_count)

    print("\nCREATING TEST SPLIT...")

    first_split = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=TEST_RATIO,
        random_state=SEED
    )

    train_valid_idx, test_idx = next(
        first_split.split(X, Y)
    )

    print("CREATING VALIDATION SPLIT...")

    second_split = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=VALID_RATIO / (TRAIN_RATIO + VALID_RATIO),
        random_state=SEED
    )

    train_local, valid_local = next(
        second_split.split(
            X[train_valid_idx],
            Y[train_valid_idx]
        )
    )

    train_idx = train_valid_idx[train_local]
    valid_idx = train_valid_idx[valid_local]

    splits = {
        "train": train_idx,
        "valid": valid_idx,
        "test": test_idx
    }

    print("\nCOPYING DATASET...")

    instance_counts = {
        split: Counter()
        for split in splits
    }

    for split, indices in splits.items():
        image_dir = OUTPUT / split / "images"
        label_dir = OUTPUT / split / "labels"

        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        for index in indices:
            image, label = images[index]

            shutil.copy2(image, image_dir / image.name)
            shutil.copy2(label, label_dir / label.name)

            for line in label.read_text(
                encoding="utf-8"
            ).splitlines():
                if line.strip():
                    class_id = int(line.split()[0])
                    instance_counts[split][class_id] += 1

        print(f"{split}: {len(indices)} images")

    new_config = {
        "path": str(OUTPUT.resolve()).replace("\\", "/"),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": class_count,
        "names": classes
    }

    with open(OUTPUT / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(new_config, f, sort_keys=False)

    print("\nCLASS INSTANCE DISTRIBUTION")
    print("=" * 55)

    for split in splits:
        print(f"\n{split.upper()}")

        for class_id, name in enumerate(classes):
            print(
                f"{name:20} | "
                f"{instance_counts[split][class_id]}"
            )

    print("\nSTRATIFICATION COMPLETED")
    print("Output:", OUTPUT.resolve())


if __name__ == "__main__":
    main()
