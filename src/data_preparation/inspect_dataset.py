
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).parent
DATASET_DIR = PROJECT_DIR / "datasets" / "raw"

print("CONSTRUCTION DATASET INSPECTION")
print("=" * 50)

for dataset in DATASET_DIR.iterdir():

    if not dataset.is_dir():
        continue

    print(f"\nDataset: {dataset.name}")
    print("-" * 50)

    yaml_files = list(dataset.rglob("data.yaml"))
    yaml_files += list(dataset.rglob("data.yml"))

    if not yaml_files:
        print("No data.yaml found!")
        continue

    for yaml_file in yaml_files:
        print(f"\nConfiguration: {yaml_file}")

        print("\nConfiguration contents:")
        with open(yaml_file, "r", encoding="utf-8") as file:
            print(file.read())

print("\nInspection completed.")
