import os, re, json, time, base64, argparse
import pandas as pd
from pathlib import Path
from PIL import Image
from io import BytesIO
import anthropic

MODEL = "claude-opus-4-5"
MAX_TOKENS = 1024
RATE_LIMIT_S = 1.0
RETRY_LIMIT = 3
RETRY_DELAY = 5

SYSTEM_PROMPT = """You are an expert aerial image analyst specializing in identifying HVAC units on commercial rooftops.
You will be given a satellite/aerial image of a building rooftop.
HVAC units typically appear as square or rectangular mechanical units, often dark grey, silver, or white colored boxes, may have visible vents or fans, usually clustered in groups on flat commercial roofs.
Return ONLY a valid JSON object with this exact structure:
{"hvac_count": <integer>, "confidence": <float 0-1>, "boxes": [{"x_center": <float 0-1>, "y_center": <float 0-1>, "width": <float 0-1>, "height": <float 0-1>, "confidence": <float 0-1>}], "notes": "<brief observation>"}
All coordinates normalized 0.0-1.0. Return ONLY the JSON — no markdown, no explanation."""

def encode_image(img_path):
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    if w > 1024 or h > 1024:
        img.thumbnail((1024, 1024), Image.LANCZOS)
        w, h = img.size
        buf = BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.standard_b64encode(buf.getvalue()).decode("utf-8")
    else:
        with open(img_path, "rb") as f:
            b64 = base64.standard_b64encode(f.read()).decode("utf-8")
    return b64, w, h

def call_claude(client, img_path):
    b64, w, h = encode_image(img_path)
    for attempt in range(1, RETRY_LIMIT + 1):
        try:
            response = client.messages.create(
                model=MODEL, max_tokens=MAX_TOKENS, system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                    {"type": "text", "text": "Identify all HVAC units on this rooftop and return their bounding boxes as JSON."}
                ]}]
            )
            raw = response.content[0].text.strip()
            raw = re.sub(r"^```json\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
            result = json.loads(raw)
            if "hvac_count" not in result or "boxes" not in result:
                raise ValueError("Missing required fields")
            result["image_width"] = w
            result["image_height"] = h
            return result
        except json.JSONDecodeError as e:
            print(f"  JSON error attempt {attempt}/{RETRY_LIMIT}: {e}")
            time.sleep(RETRY_DELAY)
        except anthropic.RateLimitError:
            print(f"  Rate limited, waiting 30s...")
            time.sleep(30)
        except anthropic.APIError as e:
            print(f"  API error attempt {attempt}/{RETRY_LIMIT}: {e}")
            time.sleep(RETRY_DELAY)
    return None

def save_yolo(boxes, out_path):
    lines = []
    for box in boxes:
        x = max(0.0, min(1.0, float(box["x_center"])))
        y = max(0.0, min(1.0, float(box["y_center"])))
        w = max(0.01, min(1.0, float(box["width"])))
        h = max(0.01, min(1.0, float(box["height"])))
        lines.append(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
    out_path.write_text("\n".join(lines))

def label_all(input_dir, output_dir, api_key):
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    client = anthropic.Anthropic(api_key=api_key)
    images = sorted(input_path.glob("building_*.png"))
    if not images:
        print(f"No images found in {input_path.resolve()}")
        return
    total = len(images)
    results, failed = [], []
    print(f"\nLabeling {total} images with Claude Vision\n")
    for i, img_path in enumerate(images, start=1):
        label_file = output_path / img_path.with_suffix(".txt").name
        meta_file = output_path / img_path.with_suffix(".json").name
        if label_file.exists() and meta_file.exists():
            print(f"[{i:3}/{total}] Skipping (exists): {img_path.name}")
            results.append(json.loads(meta_file.read_text()))
            continue
        print(f"[{i:3}/{total}] Labeling: {img_path.name} ...", end=" ", flush=True)
        result = call_claude(client, img_path)
        if result:
            count = result.get("hvac_count", 0)
            conf = result.get("confidence", 0.0)
            save_yolo(result.get("boxes", []), label_file)
            meta = {"filename": img_path.name, "hvac_count": count, "confidence": conf, "box_count": len(result.get("boxes", [])), "notes": result.get("notes", "")}
            meta_file.write_text(json.dumps(meta, indent=2))
            results.append(meta)
            print(f"found {count} HVACs (conf: {conf:.2f})")
        else:
            print("FAILED")
            failed.append(img_path.name)
        time.sleep(RATE_LIMIT_S)
    print(f"\nDone. {len(results)}/{total} images labeled.")
    if failed:
        (output_path / "failed_labels.txt").write_text("\n".join(failed))
        print(f"  {len(failed)} failed -> failed_labels.txt")
    if results:
        df = pd.DataFrame(results)
        manifest = input_path / "manifest.csv"
        if manifest.exists():
            gt = pd.read_csv(manifest)
            gt_col = next((c for c in gt.columns if "manual" in c.lower() or "estimated" in c.lower()), None)
            if gt_col:
                gt = gt.rename(columns={gt_col: "ground_truth"})
                df = df.merge(gt[["filename", "ground_truth"]], on="filename", how="left")
                df["error"] = df["hvac_count"] - df["ground_truth"]
                print(f"  Mean Absolute Error vs ground truth: {df['error'].abs().mean():.2f} HVACs")
        df.to_csv(output_path / "labeling_summary.csv", index=False)
        print(f"  Summary -> {output_path / 'labeling_summary.csv'}")
    yaml_path = output_path.parent / "dataset.yaml"
    yaml_path.write_text(f"path: {output_path.parent.resolve()}\ntrain: cropped\nval: cropped\nnc: 1\nnames:\n  0: hvac\n")
    print(f"  dataset.yaml -> {yaml_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="./cropped")
    parser.add_argument("--output", default="./labels")
    parser.add_argument("--api-key", default=os.environ.get("ANTHROPIC_API_KEY"))
    args = parser.parse_args()
    if not args.api_key:
        raise ValueError("No API key. Use --api-key or set ANTHROPIC_API_KEY env variable.\nGet yours at: https://console.anthropic.com/")
    label_all(args.input, args.output, args.api_key)

if __name__ == "__main__":
    main()
