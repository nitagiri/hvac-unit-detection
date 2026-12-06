from pathlib import Path
from PIL import Image, ImageDraw
import random

ROOT = Path("datasets/raw/rooftop_hvac")
OUTPUT = Path("experiments/dataset_preview")

OUTPUT.mkdir(parents=True, exist_ok=True)

random.seed(42)

extensions = {".jpg", ".jpeg", ".png"}

images = [
    p for p in (ROOT / "train" / "images").iterdir()
    if p.suffix.lower() in extensions
]

selected = random.sample(images, min(12, len(images)))

for i, image_path in enumerate(selected, 1):

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    width, height = image.size

    label_path = (
        ROOT / "train" / "labels"
        / f"{image_path.stem}.txt"
    )

    count = 0

    if label_path.exists():

        for line in label_path.read_text().splitlines():

            parts = line.split()

            if len(parts) != 5:
                continue

            try:
                cls, x, y, w, h = map(float, parts)

                if cls != 0 or w <= 0 or h <= 0:
                    continue

                x1 = max(0, (x - w / 2) * width)
                y1 = max(0, (y - h / 2) * height)
                x2 = min(width, (x + w / 2) * width)
                y2 = min(height, (y + h / 2) * height)

                if x2 <= x1 or y2 <= y1:
                    continue

                draw.rectangle(
                    [x1, y1, x2, y2],
                    outline="lime",
                    width=3
                )

                count += 1

            except ValueError:
                continue

    draw.rectangle([0, 0, 180, 28], fill="black")

    draw.text(
        (8, 7),
        f"HVAC annotations: {count}",
        fill="white"
    )

    output_path = OUTPUT / f"sample_{i:02d}.png"

    image.save(output_path)

    print("Saved:", output_path)

print("\nDataset visualization complete.")
