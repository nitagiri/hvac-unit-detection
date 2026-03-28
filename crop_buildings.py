import argparse
import pandas as pd
from pathlib import Path
from PIL import Image

def center_crop(img, crop_size):
    w, h = img.size
    left   = (w - crop_size) // 2
    top    = (h - crop_size) // 2
    right  = left + crop_size
    bottom = top  + crop_size
    return img.crop((left, top, right, bottom))

def crop_all(input_dir, output_dir, crop_size):
    input_path  = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    images = sorted([f for f in input_path.glob("building_*.png")])
    if not images:
        print(f"No building_*.png files found in {input_path.resolve()}")
        return
    total = len(images)
    print(f"\nCropping {total} images ({crop_size}x{crop_size}) -> {output_path.resolve()}\n")
    for i, img_path in enumerate(images, start=1):
        out_file = output_path / img_path.name
        if out_file.exists():
            print(f"[{i:3}/{total}] Skipping (exists): {img_path.name}")
            continue
        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        if crop_size > w or crop_size > h:
            img.save(out_file, format="PNG")
        else:
            center_crop(img, crop_size).save(out_file, format="PNG")
        print(f"[{i:3}/{total}] Cropped: {img_path.name}")
    print(f"\nDone. {total} cropped images saved to: {output_path.resolve()}")
    manifest_src = input_path / "manifest.csv"
    if manifest_src.exists():
        df = pd.read_csv(manifest_src)
        df["cropped_filename"] = df["filename"]
        df.to_csv(output_path / "manifest.csv", index=False)
        print(f"  Manifest saved -> {output_path / 'manifest.csv'}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  default="./tiles")
    parser.add_argument("--output", default="./cropped")
    parser.add_argument("--size",   type=int, default=320)
    args = parser.parse_args()
    crop_all(args.input, args.output, args.size)

if __name__ == "__main__":
    main()
