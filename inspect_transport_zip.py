"""Inspect Transport_data.zip without extracting its 1.64 GB contents.

Usage (PowerShell):
    python inspect_transport_zip.py
    python inspect_transport_zip.py "C:\\Users\\you\\Downloads\\Transport_data.zip"

This script is read-only; it only lists image files and candidate class folders.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path, PurePosixPath
from sys import argv
from zipfile import ZipFile, BadZipFile

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def main() -> None:
    archive = Path(argv[1]).expanduser() if len(argv) > 1 else Path.home() / "Downloads" / "Transport_data.zip"
    if not archive.is_file():
        raise SystemExit(f"ZIP not found: {archive}\nProvide its location as a command-line argument.")

    try:
        with ZipFile(archive) as zf:
            # Iterate just the ZIP's index; do not unpack image data.
            images = [
                info.filename
                for info in zf.infolist()
                if not info.is_dir()
                and PurePosixPath(info.filename).suffix.lower() in IMAGE_EXTENSIONS
                and "__MACOSX" not in PurePosixPath(info.filename).parts
            ]
    except BadZipFile as exc:
        raise SystemExit(f"Could not read ZIP index: {exc}") from exc

    print(f"ZIP: {archive}")
    print(f"Image files found: {len(images):,}")
    print("\nFIRST 20 IMAGE PATHS (to understand the folder structure)")
    for name in images[:20]:
        print(" -", name)

    counts = Counter(str(PurePosixPath(name).parent) for name in images)
    print("\nTOP 50 FOLDERS CONTAINING IMAGES")
    for folder, count in counts.most_common(50):
        print(f"{count:>6,}   {folder}")

    if not images:
        print("\nNo matching images found. Check whether there are nested ZIPs or unusual file extensions.")
    print("\nShare the output with your team to choose allowed classes (NOT cars or bicycles).")


if __name__ == "__main__":
    main()
