
from pathlib import Path
from collections import defaultdict, Counter
import hashlib
import shutil
import yaml
import math

RAW = Path("datasets/raw")
OUT = Path("datasets/merged_clean")

CLASSES = [
    "Excavator", "Gloves", "Hardhat", "Ladder", "Mask",
    "NO-Hardhat", "NO-Mask", "NO-Safety Vest", "Person",
    "SUV", "Safety Cone", "Safety Vest", "Bus", "Dump Truck",
    "Fire Hydrant", "Machinery", "Mini-van", "Sedan", "Semi",
    "Trailer", "Truck", "Truck and Trailer", "Van", "Vehicle",
    "Wheel Loader", "Fall-Detected", "Goggles", "NO-Gloves",
    "NO-Goggles"
]

CLASS_LOOKUP = {name.lower(): i for i, name in enumerate(CLASSES)}
PRIORITY = {"test": 0, "valid": 1, "train": 2}


def normalize(name):
    name = str(name).strip().lower()
    return "excavator" if name == "excavators" else name


def get_hash(path):
    h = hashlib.md5()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def read_label(path, source_names):
    annotations = []

    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 5:
            raise ValueError("Expected 5 annotation values")

        source_id = int(parts[0])

        if not 0 <= source_id < len(source_names):
            raise ValueError("Invalid source class ID")

        name = normalize(source_names[source_id])

        if name not in CLASS_LOOKUP:
            raise ValueError(f"Unmapped class: {name}")

        coords = [float(x) for x in parts[1:]]

        if not all(math.isfinite(x) for x in coords):
            raise ValueError("Invalid numeric coordinates")

        xc, yc, w, h = coords

        if not (
            0 <= xc <= 1 and 0 <= yc <= 1
            and 0 < w <= 1 and 0 < h <= 1
        ):
            raise ValueError("Invalid bounding box")

        annotations.append((
            CLASS_LOOKUP[name],
            *[f"{x:.8f}" for x in coords]
        ))

    return tuple(sorted(annotations))


def load_class_names(config):
    names = config["names"]

    if isinstance(names, dict):
        names = [
            names[k] for k in sorted(names, key=lambda x: int(x))
        ]

    return names


def main():

    if not RAW.exists():
        raise FileNotFoundError(f"Raw dataset folder not found: {RAW}")

    if OUT.exists() and any(OUT.iterdir()):
        raise RuntimeError(
            "merged_clean already contains files. "
            "Rename or inspect it before running again."
        )

    records = []
    size_groups = defaultdict(list)

    missing = 0
    invalid = 0
    scanned = 0

    print("STEP 1: Scanning files and reading labels")

    for dataset in sorted(RAW.iterdir()):

        yaml_path = dataset / "data.yaml"

        if not dataset.is_dir() or not yaml_path.exists():
            continue

        with yaml_path.open(encoding="utf-8") as f:
            config = yaml.safe_load(f)

        names = load_class_names(config)

        for split in ["train", "valid", "test"]:

            folder = dataset / split / "images"
            label_folder = dataset / split / "labels"

            if not folder.exists():
                continue

            for image in folder.iterdir():

                if not image.is_file():
                    continue

                scanned += 1
                label = label_folder / (image.stem + ".txt")

                if not label.exists():
                    missing += 1
                    continue

                try:
                    annotation = read_label(label, names)
                    size = image.stat().st_size

                    record = {
                        "dataset": dataset.name,
                        "split": split,
                        "image": image,
                        "annotation": annotation,
                        "size": size
                    }

                    records.append(record)
                    size_groups[size].append(record)

                except Exception as e:
                    invalid += 1
                    print("Invalid:", image.name, "-", e)

                if scanned % 5000 == 0:
                    print("Scanned:", scanned)

    print("\nScanning completed")
    print("Total scanned:", scanned)
    print("Valid images:", len(records))
    print("Missing labels:", missing)
    print("Invalid annotations:", invalid)

    print("\nSTEP 2: Hashing same-size candidates")

    hash_groups = defaultdict(list)
    candidate_count = 0
    hashed = 0

    for size, group in size_groups.items():

        if len(group) < 2:
            continue

        for record in group:

            digest = get_hash(record["image"])
            hash_groups[digest].append(record)

            record["hash"] = digest

            candidate_count += 1
            hashed += 1

            if hashed % 5000 == 0:
                print("Hashed candidates:", hashed)

    duplicate_groups = 0
    cross_split_groups = 0
    conflicts = 0
    selected = []

    for digest, group in hash_groups.items():

        if len(group) > 1:

            duplicate_groups += 1

            if len({r["split"] for r in group}) > 1:
                cross_split_groups += 1

            versions = {r["annotation"] for r in group}

            if len(versions) > 1:
                conflicts += 1
                continue

        selected.append(
            min(
                group,
                key=lambda r: (
                    PRIORITY[r["split"]],
                    r["dataset"],
                    r["image"].name
                )
            )
        )

    # Unique-size images cannot be exact byte duplicates.
    for size, group in size_groups.items():

        if len(group) == 1:
            selected.extend(group)

    print("\nDuplicate analysis completed")
    print("Hash candidates:", candidate_count)
    print("Duplicate groups:", duplicate_groups)
    print("Cross-split groups:", cross_split_groups)
    print("Conflicting groups excluded:", conflicts)
    print("Selected images:", len(selected))

    print("\nSTEP 3: Creating clean dataset")

    for split in ["train", "valid", "test"]:

        (OUT / split / "images").mkdir(
            parents=True, exist_ok=True
        )

        (OUT / split / "labels").mkdir(
            parents=True, exist_ok=True
        )

    counts = Counter()

    for i, record in enumerate(selected, 1):

        split = record["split"]
        image = record["image"]

        # Short, unique filenames. No additional hashing.
        filename = f"img_{i:06d}"

        image_name = filename + image.suffix.lower()
        label_name = filename + ".txt"

        destination_image = OUT / split / "images" / image_name
        destination_label = OUT / split / "labels" / label_name

        shutil.copy2(image, destination_image)

        label_text = "\n".join(
            " ".join([str(a[0]), *a[1:]])
            for a in record["annotation"]
        )

        destination_label.write_text(
            label_text,
            encoding="utf-8"
        )

        counts[split] += 1

        if i % 1000 == 0 or i == len(selected):
            print(f"Copied {i}/{len(selected)}")

    print("\nSTEP 4: Writing data.yaml")

    config = {
        "path": str(OUT.resolve()).replace("\\", "/"),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(CLASSES),
        "names": CLASSES
    }

    with (OUT / "data.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    print("\nMERGE COMPLETED")
    print("=" * 40)
    print("Train:", counts["train"])
    print("Validation:", counts["valid"])
    print("Test:", counts["test"])
    print("Total:", sum(counts.values()))
    print("Missing labels:", missing)
    print("Invalid annotations:", invalid)
    print("Conflicting duplicate groups:", conflicts)
    print("Output:", OUT.resolve())


if __name__ == "__main__":
    main()
