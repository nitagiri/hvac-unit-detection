from pathlib import Path
import math

ROOT = Path("datasets/processed/rooftop_hvac")

converted = 0
total_boxes = 0
updates = {}

for split in ["train", "valid", "test"]:

    for label in sorted((ROOT / split / "labels").glob("*.txt")):

        cleaned = []

        for number, line in enumerate(
            label.read_text().splitlines(), 1
        ):

            parts = line.split()

            if not parts:
                continue

            cls = int(parts[0])
            coords = list(map(float, parts[1:]))

            if cls != 0:
                raise ValueError(f"Unexpected class: {label}:{number}")

            if not all(math.isfinite(v) for v in coords):
                raise ValueError(f"Invalid values: {label}:{number}")

            # Standard YOLO bounding box
            if len(parts) == 5:
                x, y, w, h = coords

            # Polygon annotation
            elif len(coords) >= 6 and len(coords) % 2 == 0:

                if not all(0 <= v <= 1 for v in coords):
                    raise ValueError(f"Invalid polygon: {label}:{number}")

                xs = coords[0::2]
                ys = coords[1::2]

                xmin, xmax = min(xs), max(xs)
                ymin, ymax = min(ys), max(ys)

                x = (xmin + xmax) / 2
                y = (ymin + ymax) / 2
                w = xmax - xmin
                h = ymax - ymin

                converted += 1

                print("Converted polygon:")
                print("  Split:", split)
                print("  File:", label.name)
                print("  Original:", line)
                print(
                    f"  New: {cls} {x:.8f} {y:.8f} "
                    f"{w:.8f} {h:.8f}"
                )

            else:
                raise ValueError(
                    f"Unsupported annotation: {label}:{number}"
                )

            if not (
                0 <= x <= 1 and
                0 <= y <= 1 and
                0 < w <= 1 and
                0 < h <= 1 and
                x - w / 2 >= -0.001 and
                y - h / 2 >= -0.001 and
                x + w / 2 <= 1.001 and
                y + h / 2 <= 1.001
            ):
                raise ValueError(f"Invalid box: {label}:{number}")

            cleaned.append(
                f"{cls} {x:.8f} {y:.8f} {w:.8f} {h:.8f}"
            )

            total_boxes += 1

        updates[label] = "\n".join(cleaned) + "\n"

# Write only after all annotations pass validation.
for label, content in updates.items():
    label.write_text(content)

print("\n" + "=" * 50)
print("DATASET CLEANING COMPLETE")
print("=" * 50)
print("Converted polygons:", converted)
print("Total bounding boxes:", total_boxes)
