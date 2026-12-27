
from pathlib import Path

RAW = Path("datasets/raw")

for dataset in RAW.iterdir():
    if not dataset.is_dir():
        continue

    print(f"\n{'='*65}\n{dataset.name}\n{'='*65}")

    for split in ["train", "valid", "test"]:
        label_dir = dataset / split / "labels"

        if not label_dir.exists():
            continue

        for file in label_dir.glob("*.txt"):
            try:
                file.read_text(encoding="utf-8")
            except Exception as error:
                print(f"\nUnreadable: {file}")
                print(f"Reason: {repr(error)}")
