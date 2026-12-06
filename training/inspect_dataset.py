import sys
from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image
import hashlib
import math
import statistics

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "datasets/raw/rooftop_hvac")

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

SPLITS = ["train", "valid", "test"]

hashes = defaultdict(list)

total_images = 0
total_objects = 0
total_missing = 0
total_invalid = 0
total_empty = 0

box_widths = []
box_heights = []

print("=" * 60)
print("ROOFTOP HVAC DATASET INSPECTION")
print("=" * 60)

for split in SPLITS:

    image_dir = ROOT / split / "images"
    label_dir = ROOT / split / "labels"

    if not image_dir.exists():
        print(f"\n{split.upper()}: Directory not found")
        continue

    images = sorted(
        p for p in image_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
    )

    labels = list(label_dir.glob("*.txt"))

    sizes = Counter()
    classes = Counter()

    objects = 0
    missing = 0
    invalid = 0
    empty = 0
    unreadable = 0

    print("\n" + "-" * 60)
    print(split.upper())
    print("-" * 60)

    for img in images:

        try:
            with Image.open(img) as im:
                width, height = im.size
                im.verify()

            sizes[(width, height)] += 1

            digest = hashlib.sha256(
                img.read_bytes()
            ).hexdigest()

            hashes[digest].append((split, img.name))

        except Exception as e:
            print("Unreadable image:", img.name, e)
            unreadable += 1
            continue

        label = label_dir / f"{img.stem}.txt"

        if not label.exists():
            missing += 1
            print("Missing label:", img.name)
            continue

        lines = [
            line.strip()
            for line in label.read_text().splitlines()
            if line.strip()
        ]

        if not lines:
            empty += 1

        for line in lines:

            try:
                parts = line.split()

                if len(parts) != 5:
                    raise ValueError("Incorrect format")

                cls = int(parts[0])
                x, y, w, h = map(float, parts[1:])

                if cls != 0:
                    raise ValueError("Unexpected class")

                if not all(
                    math.isfinite(v)
                    for v in (x, y, w, h)
                ):
                    raise ValueError("Non-finite value")

                if not (
                    0 <= x <= 1
                    and 0 <= y <= 1
                    and 0 < w <= 1
                    and 0 < h <= 1
                ):
                    raise ValueError("Invalid coordinates")

                tolerance = 0.001

                if (
                    x - w / 2 < -tolerance
                    or y - h / 2 < -tolerance
                    or x + w / 2 > 1 + tolerance
                    or y + h / 2 > 1 + tolerance
                ):
                    raise ValueError("Box outside image")

                classes[cls] += 1
                objects += 1

                box_widths.append(w * width)
                box_heights.append(h * height)

            except Exception as e:
                invalid += 1
                print("Invalid annotation:", label.name, e)

    print("Images:", len(images))
    print("Label files:", len(labels))
    print("Valid HVAC annotations:", objects)
    print("Missing labels:", missing)
    print("Empty labels:", empty)
    print("Invalid annotation rows:", invalid)
    print("Unreadable images:", unreadable)
    print("Image resolutions:", dict(sizes))
    print("Class distribution:", dict(classes))

    total_images += len(images)
    total_objects += objects
    total_missing += missing
    total_invalid += invalid
    total_empty += empty

print("\n" + "=" * 60)
print("DUPLICATE IMAGE CHECK")
print("=" * 60)

duplicates = 0
cross_split = 0

for digest, entries in hashes.items():

    if len(entries) > 1:
        duplicates += len(entries) - 1

        split_names = {entry[0] for entry in entries}

        if len(split_names) > 1:
            cross_split += 1
            print("Cross-split duplicate:", entries)

print("Exact duplicate images:", duplicates)
print("Cross-split duplicate groups:", cross_split)

print("\n" + "=" * 60)
print("DATASET SUMMARY")
print("=" * 60)

print("Total images:", total_images)
print("Total HVAC annotations:", total_objects)
print("Total missing labels:", total_missing)
print("Total empty labels:", total_empty)
print("Total invalid annotations:", total_invalid)

if total_images:
    print(
        "Average HVAC units per image:",
        round(total_objects / total_images, 2)
    )

if box_widths:
    print(
        "Median box width:",
        round(statistics.median(box_widths), 2),
        "pixels"
    )

    print(
        "Median box height:",
        round(statistics.median(box_heights), 2),
        "pixels"
    )

    small = sum(
        1 for w, h in zip(box_widths, box_heights)
        if w < 32 and h < 32
    )

    print("Boxes smaller than 32x32:", small)

    print(
        "Small-object percentage:",
        round(100 * small / len(box_widths), 2),
        "%"
    )

print("\nInspection complete.")
