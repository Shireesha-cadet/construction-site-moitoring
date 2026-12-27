
from pathlib import Path
import yaml

# Final unified class list
UNIFIED_CLASSES = [
    "Excavator", "Gloves", "Hardhat", "Ladder", "Mask",
    "NO-Hardhat", "NO-Mask", "NO-Safety Vest", "Person",
    "SUV", "Safety Cone", "Safety Vest", "Bus", "Dump Truck",
    "Fire Hydrant", "Machinery", "Mini-van", "Sedan", "Semi",
    "Trailer", "Truck", "Truck and Trailer", "Van", "Vehicle",
    "Wheel Loader", "Fall-Detected", "Goggles", "NO-Gloves",
    "NO-Goggles"
]

# Convert names to a consistent format
def normalize(name):
    name = name.strip().lower()
    if name == "excavators":
        return "excavator"
    return name

# Unified name -> class ID
CLASS_TO_ID = {
    normalize(name): i
    for i, name in enumerate(UNIFIED_CLASSES)
}

RAW = Path("datasets/raw")

for dataset in RAW.iterdir():
    if not dataset.is_dir():
        continue

    yaml_file = dataset / "data.yaml"

    if not yaml_file.exists():
        print(f"\nMissing YAML: {dataset.name}")
        continue

    with open(yaml_file, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    source_names = data["names"]

    if isinstance(source_names, dict):
        source_names = [
            source_names[i] for i in sorted(source_names)
        ]

    print(f"\nDataset: {dataset.name}")
    print("-" * 45)

    for old_id, name in enumerate(source_names):
        key = normalize(str(name))

        if key not in CLASS_TO_ID:
            print(f"UNMAPPED: {old_id} -> {name}")
        else:
            print(
                f"Old ID {old_id:2} -> "
                f"New ID {CLASS_TO_ID[key]:2} -> {name}"
            )

print("\nClass mapping check completed.")
