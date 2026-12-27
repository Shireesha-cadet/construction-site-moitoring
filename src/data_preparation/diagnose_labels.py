
from pathlib import Path

RAW_DIR = Path(__file__).parent / "datasets" / "raw"

for dataset in RAW_DIR.iterdir():
    if not dataset.is_dir():
        continue

    for split in ["train", "valid", "test"]:
        label_dir = dataset / split / "labels"

        if not label_dir.exists():
            continue

        for label in label_dir.glob("*.txt"):
            try:
                label.read_text(encoding="utf-8")
            except Exception as error:
                print("\nUnreadable label:")
                print("Dataset:", dataset.name)
                print("Split:", split)
                print("File:", label.name)
                print("Exists:", label.exists())

                try:
                    raw = label.read_bytes()
                    print("File size:", len(raw), "bytes")
                    print("Raw content:", repr(raw[:100]))
                except Exception as read_error:
                    print("Cannot read bytes:", repr(read_error))

                print("Error:", repr(error))
