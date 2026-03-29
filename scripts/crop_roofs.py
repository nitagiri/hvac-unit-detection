import os
from PIL import Image

IMG_DIR = "data/labels/images/train"
LBL_DIR = "data/labels/labels/train"
OUT_DIR = "data/cropped_roofs"

os.makedirs(OUT_DIR, exist_ok=True)

valid_exts = (".png", ".jpg", ".jpeg")

for img_name in os.listdir(IMG_DIR):
    if not img_name.lower().endswith(valid_exts):
        continue

    base_name = os.path.splitext(img_name)[0]
    img_path = os.path.join(IMG_DIR, img_name)
    label_path = os.path.join(LBL_DIR, base_name + ".txt")

    if not os.path.exists(label_path):
        print(f"Missing label for {img_name}")
        continue

    image = Image.open(img_path)
    w, h = image.size

    with open(label_path, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    if not lines:
        print(f"Empty label file for {img_name}")
        continue

    all_x = []
    all_y = []

    for line in lines:
        parts = list(map(float, line.split()))
        if len(parts) < 7:
            print(f"Bad segmentation label in {label_path}")
            continue

        coords = parts[1:]  # skip class id
        xs = coords[0::2]
        ys = coords[1::2]

        all_x.extend(xs)
        all_y.extend(ys)

    if not all_x or not all_y:
        print(f"No usable coordinates in {label_path}")
        continue

    x1 = max(0, int(min(all_x) * w))
    y1 = max(0, int(min(all_y) * h))
    x2 = min(w, int(max(all_x) * w))
    y2 = min(h, int(max(all_y) * h))

    if x2 <= x1 or y2 <= y1:
        print(f"Invalid crop box for {img_name}")
        continue

    cropped = image.crop((x1, y1, x2, y2))
    out_path = os.path.join(OUT_DIR, img_name)
    cropped.save(out_path)

    print(f"Cropped: {img_name}")