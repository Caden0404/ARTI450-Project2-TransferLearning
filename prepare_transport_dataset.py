r"""Build a small, reproducible transfer-learning dataset from Transport_data.zip.

Chooses bus, boat, and helicopter (allowed by the course assignment).
Reads ONLY those classes from the ZIP, removes exact duplicate images, converts
images to RGB, letterboxes them to 224x224, and makes stratified 70/15/15 splits.
Does not modify or extract the entire original ZIP.

Windows PowerShell:
    cd "$HOME\Downloads"
    py -m pip install pillow
    py .\prepare_transport_dataset.py

Optional:
    py .\prepare_transport_dataset.py "C:\path\to\Transport_data.zip"

Outputs:
    Downloads/ARTI450_TransferLearning/dataset/{train,val,test}/{bus,boat,helicopter}
    Downloads/ARTI450_TransferLearning/dataset_manifest.csv
    Downloads/ARTI450_TransferLearning/dataset_summary.json
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

try:
    from PIL import Image, ImageOps, UnidentifiedImageError
except ImportError:
    raise SystemExit("Pillow is needed. In PowerShell, run: py -m pip install pillow")

CLASSES = ("bus", "boat", "helicopter")
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SEED = 42
TARGET_SIZE = (224, 224)


def locate_image_class(name: str) -> str | None:
    parts = PurePosixPath(name).parts
    if not parts or PurePosixPath(name).suffix.lower() not in ALLOWED_EXTENSIONS:
        return None
    if "__MACOSX" in parts or PurePosixPath(name).name.startswith("."):
        return None
    # Original archive shown by the inspector: vehicle_data/{class}/{filename}.
    # Match the folder immediately before the filename so unrelated paths
    # containing a class word do not get included accidentally.
    if len(parts) >= 2 and parts[-2].lower() in CLASSES:
        return parts[-2].lower()
    return None


def images_for_class(zf: ZipFile) -> dict[str, list]:
    groups = {label: [] for label in CLASSES}
    for info in zf.infolist():
        if info.is_dir():
            continue
        label = locate_image_class(info.filename)
        if label is not None:
            groups[label].append(info)
    return groups


def main() -> None:
    zip_path = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "Downloads" / "Transport_data.zip"
    if not zip_path.is_file():
        raise SystemExit(f"Cannot find ZIP at {zip_path}\nPlace this script beside Transport_data.zip in Downloads, or pass the ZIP path.")

    output_root = zip_path.parent / "ARTI450_TransferLearning"
    dataset_root = output_root / "dataset"
    if output_root.exists():
        raise SystemExit(
            f"Output folder already exists: {output_root}\n"
            "To avoid overwriting anything, rename or move that output folder before running again."
        )

    print(f"ZIP: {zip_path}")
    print("Selected classes: " + ", ".join(CLASSES))
    print("Only selected image files will be read; the complete ZIP will NOT be extracted.\n")

    # Store candidate images in memory only long enough to remove duplicates
    # and make class-specific random splits. Only 558 candidate files in the
    # inspected archive, so this list of image bytes is manageable.
    candidates: dict[str, list[dict]] = {label: [] for label in CLASSES}
    seen_hashes: dict[str, str] = {}
    skipped = Counter()
    try:
        with ZipFile(zip_path) as archive:
            groups = images_for_class(archive)
            for label in CLASSES:
                print(f"{label}: {len(groups[label])} candidate images")
                for info in sorted(groups[label], key=lambda x: x.filename):
                    try:
                        with archive.open(info) as source:
                            raw = source.read()
                        with Image.open(io.BytesIO(raw)) as source_img:
                            # Normalize EXIF orientation and modes; no cropping.
                            rgb = ImageOps.exif_transpose(source_img).convert("RGB")
                            width, height = rgb.size
                            if width < 16 or height < 16:
                                skipped["very small image"] += 1
                                continue
                            # Hash decoded RGB pixels, not filename or compressed bytes.
                            digest = hashlib.sha256(
                                f"{width}x{height}:".encode() + rgb.tobytes()
                            ).hexdigest()
                            if digest in seen_hashes:
                                skipped["exact duplicate image"] += 1
                                continue
                            seen_hashes[digest] = info.filename
                            fitted = ImageOps.pad(
                                rgb,
                                TARGET_SIZE,
                                method=Image.Resampling.LANCZOS,
                                color=(114, 114, 114),
                                centering=(0.5, 0.5),
                            )
                            buffer = io.BytesIO()
                            fitted.save(buffer, format="JPEG", quality=91, optimize=True)
                            candidates[label].append({
                                "source": info.filename,
                                "sha256_rgb": digest,
                                "original_width": width,
                                "original_height": height,
                                "jpeg": buffer.getvalue(),
                            })
                    except (OSError, ValueError, UnidentifiedImageError) as exc:
                        skipped["unreadable image"] += 1
                        print(f"  Skipping unreadable file: {info.filename} ({exc})")
    except BadZipFile as exc:
        raise SystemExit(f"Unable to read ZIP: {exc}") from exc

    for label in CLASSES:
        n = len(candidates[label])
        if n < 30:
            raise SystemExit(
                f"After checking images, class {label} has only {n} usable images. "
                "No dataset folder was created. Choose another class."
            )

    manifest = []
    counts = defaultdict(Counter)
    rng = random.Random(SEED)
    print("\nCREATING DATASET")
    for label in CLASSES:
        items = candidates[label]
        rng.shuffle(items)
        n = len(items)
        n_train = round(n * 0.70)
        n_val = round(n * 0.15)
        allocations = (("train", items[:n_train]),
                       ("val", items[n_train:n_train + n_val]),
                       ("test", items[n_train + n_val:]))
        for split, rows in allocations:
            target_dir = dataset_root / split / label
            target_dir.mkdir(parents=True, exist_ok=True)
            for i, item in enumerate(rows, start=1):
                name = f"{label}_{i:04d}.jpg"
                target = target_dir / name
                target.write_bytes(item["jpeg"])
                manifest.append({
                    "split": split,
                    "class": label,
                    "file": target.relative_to(output_root).as_posix(),
                    "source_archive_path": item["source"],
                    "original_width": item["original_width"],
                    "original_height": item["original_height"],
                    "sha256_original_decoded_rgb": item["sha256_rgb"],
                })
                counts[split][label] += 1
        print(f"  {label:11s}: train={counts['train'][label]}, val={counts['val'][label]}, test={counts['test'][label]}")

    manifest_path = output_root / "dataset_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)

    summary = {
        "source_zip": str(zip_path),
        "classes": list(CLASSES),
        "seed": SEED,
        "target_size": [224, 224],
        "color_mode": "RGB",
        "resizing": "keep aspect ratio, pad with neutral gray to 224x224",
        "counts": {split: dict(counts[split]) for split in ("train", "val", "test")},
        "total": len(manifest),
        "skipped": dict(skipped),
        "important": "Use the same splits for all four architectures. Apply each architecture's preprocess_input at model input time. Never tune using test images.",
    }
    (output_root / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nDONE: {len(manifest)} usable images prepared.")
    print(f"Train: {sum(counts['train'].values())}, validation: {sum(counts['val'].values())}, test: {sum(counts['test'].values())}")
    if skipped:
        print("Skipped:", dict(skipped))
    print(f"Dataset directory: {dataset_root}")
    print(f"Manifest: {manifest_path}")
    print("The original ZIP was not changed.")


if __name__ == "__main__":
    main()
