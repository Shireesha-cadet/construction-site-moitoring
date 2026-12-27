
from pathlib import Path
from zipfile import ZipFile
import os

PROJECT = Path(__file__).parent
RAW = PROJECT / "datasets" / "raw"

DATASETS = [
    (
        "Construction Site Safety.v30-raw-images_latestversion.yolo26",
        r"E:\Construction Site Safety.v30-raw-images_latestversion.yolo26.zip"
    ),
    (
        "Excavators.v5-augmented3x_accuratemodel.yolo26",
        r"E:\Excavators.v5-augmented3x_accuratemodel.yolo26.zip"
    ),
    (
        "Personal Protective Equipment - Combined Model.v8i.yolo26",
        r"E:\Personal Protective Equipment - Combined Model.v8i.yolo26.zip"
    )
]

def windows_path(path):
    path = os.path.abspath(str(path))
    if os.name == "nt" and not path.startswith("\\\\?\\"):
        return "\\\\?\\" + path
    return path

for dataset_name, zip_file in DATASETS:

    print("\n" + "=" * 65)
    print("DATASET:", dataset_name)
    print("=" * 65)

    dataset_root = windows_path(RAW / dataset_name)

    recovered = 0
    existing = 0
    failed = 0

    with ZipFile(zip_file, "r") as archive:

        for member in archive.infolist():

            if member.is_dir():
                continue

            parts = member.filename.replace("\\", "/").split("/")

            destination_parts = None

            for i in range(len(parts) - 2):
                if (
                    parts[i] in ["train", "valid", "test"]
                    and parts[i + 1] in ["images", "labels"]
                ):
                    destination_parts = parts[i:]
                    break

            if destination_parts is None:
                continue

            target = os.path.join(dataset_root, *destination_parts)

            if os.path.exists(target):
                existing += 1
                continue

            try:
                os.makedirs(os.path.dirname(target), exist_ok=True)

                with archive.open(member) as source:
                    with open(target, "wb") as destination:
                        while True:
                            chunk = source.read(1024 * 1024)
                            if not chunk:
                                break
                            destination.write(chunk)

                recovered += 1
                print("RECOVERED:", member.filename)

            except Exception as error:
                failed += 1
                print("FAILED:", member.filename)
                print("Reason:", repr(error))

    print("\nSUMMARY")
    print("Recovered:", recovered)
    print("Already existed:", existing)
    print("Failed:", failed)

print("\nRECOVERY COMPLETED")
