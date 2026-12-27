


from pathlib import Path
from collections import Counter
import shutil
import yaml

SOURCE = Path("datasets/merged_clean")
OUTPUT = Path("datasets/merged_refined")

NEW_CLASSES = [
    "Person",
    "Hardhat",
    "NO-Hardhat",
    "Gloves",
    "NO-Gloves",
    "Goggles",
    "NO-Goggles",
    "Mask",
    "NO-Mask",
    "Safety Vest",
    "NO-Safety Vest",
    "Excavator",
    "Wheel Loader",
    "Dump Truck",
    "Ladder",
    "Safety Cone",
    "Fall-Detected",
    "Vehicle"
]

NEW_LOOKUP = {
    name.lower(): i
    for i, name in enumerate(NEW_CLASSES)
}

# Vehicle subclasses are combined into one class.
VEHICLE_CLASSES = {
    "suv",
    "bus",
    "mini-van",
    "sedan",
    "semi",
    "trailer",
    "truck",
    "truck and trailer",
    "van",
    "vehicle"
}


def get_new_class(old_name):
    name = old_name.strip().lower()

    if name in VEHICLE_CLASSES:
        return NEW_LOOKUP["vehicle"]

    if name in NEW_LOOKUP:
        return NEW_LOOKUP[name]

    return None


def main():

    if not SOURCE.exists():
        raise FileNotFoundError("Source dataset not found.")

    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError(
            "merged_refined already contains files. "
            "Inspect it before running again."
        )

    with open(SOURCE / "data.yaml", encoding="utf-8") as f:
        old_config = yaml.safe_load(f)

    old_classes = old_config["names"]

    if isinstance(old_classes, dict):
        old_classes = [
            old_classes[k]
            for k in sorted(old_classes, key=lambda x: int(x))
        ]

    mapping = {}

    print("CLASS MAPPING")
    print("=" * 50)

    for old_id, old_name in enumerate(old_classes):

        new_id = get_new_class(old_name)
        mapping[old_id] = new_id

        destination = (
            NEW_CLASSES[new_id]
            if new_id is not None
            else "EXCLUDED"
        )

        print(f"{old_id:2} | {old_name:20} -> {destination}")

    counts = {
        split: Counter()
        for split in ["train", "valid", "test"]
    }

    dropped = Counter()
    total_images = Counter()

    print("\nCREATING REFINED DATASET")

    for split in ["train", "valid", "test"]:

        source_images = SOURCE / split / "images"
        source_labels = SOURCE / split / "labels"

        output_images = OUTPUT / split / "images"
        output_labels = OUTPUT / split / "labels"

        output_images.mkdir(parents=True, exist_ok=True)
        output_labels.mkdir(parents=True, exist_ok=True)

        for image in source_images.iterdir():

            if not image.is_file():
                continue

            label = source_labels / (image.stem + ".txt")

            if not label.exists():
                raise FileNotFoundError(
                    f"Missing label: {label}"
                )

            new_annotations = []

            for line in label.read_text(
                encoding="utf-8"
            ).splitlines():

                if not line.strip():
                    continue

                parts = line.split()
                old_id = int(parts[0])

                if old_id not in mapping:
                    raise ValueError(
                        f"Unknown class ID {old_id}: {label}"
                    )

                new_id = mapping[old_id]

                if new_id is None:
                    dropped[split] += 1
                    continue

                new_annotations.append(
                    " ".join([str(new_id), *parts[1:]])
                )

                counts[split][new_id] += 1

            # Keep images even if all their annotations
            # were excluded. They become background examples.
            shutil.copy2(
                image,
                output_images / image.name
            )

            (output_labels / label.name).write_text(
                "\n".join(new_annotations),
                encoding="utf-8"
            )

            total_images[split] += 1

        print(
            f"{split}: {total_images[split]} images copied"
        )

    new_config = {
        "path": str(OUTPUT.resolve()).replace("\\", "/"),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(NEW_CLASSES),
        "names": NEW_CLASSES
    }

    with open(
        OUTPUT / "data.yaml",
        "w",
        encoding="utf-8"
    ) as f:
        yaml.safe_dump(
            new_config,
            f,
            sort_keys=False
        )

    print("\nREFINEMENT COMPLETED")
    print("=" * 50)

    for split in ["train", "valid", "test"]:

        print(f"\n{split.upper()}")
        print("Images:", total_images[split])
        print("Excluded annotations:", dropped[split])

        for class_id, name in enumerate(NEW_CLASSES):
            print(
                f"{class_id:2} | {name:20} | "
                f"{counts[split][class_id]}"
            )

    print("\nTotal images:", sum(total_images.values()))
    print("Number of classes:", len(NEW_CLASSES))
    print("Output:", OUTPUT.resolve())


if __name__ == "__main__":
    main()
