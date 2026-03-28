import os
import time
import argparse
import requests
import pandas as pd
from pathlib import Path
from PIL import Image
from io import BytesIO

MAPBOX_STYLE  = "mapbox/satellite-v9"
IMAGE_SIZE    = 512
ZOOM_LEVEL    = 19
RETRY_LIMIT   = 3
RETRY_DELAY   = 2
RATE_LIMIT_MS = 200

def build_url(lat, lon, token, zoom):
    return (
        f"https://api.mapbox.com/styles/v1/{MAPBOX_STYLE}/static/"
        f"{lon},{lat},{zoom}/"
        f"{IMAGE_SIZE}x{IMAGE_SIZE}"
        f"?access_token={token}"
    )

def fetch_tile(lat, lon, token, zoom):
    url = build_url(lat, lon, token, zoom)
    for attempt in range(1, RETRY_LIMIT + 1):
        try:
            response = requests.get(url, timeout=15)
            if response.status_code == 200:
                return Image.open(BytesIO(response.content)).convert("RGB")
            elif response.status_code == 401:
                raise ValueError("Invalid Mapbox token.")
            elif response.status_code == 429:
                print(f"  Rate limited. Waiting 5s...")
                time.sleep(5)
            else:
                print(f"  HTTP {response.status_code} on attempt {attempt}/{RETRY_LIMIT}")
                time.sleep(RETRY_DELAY)
        except requests.exceptions.RequestException as e:
            print(f"  Network error on attempt {attempt}/{RETRY_LIMIT}: {e}")
            time.sleep(RETRY_DELAY)
    return None

def load_coordinates(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    lat_col = next((c for c in df.columns if "lat" in c), None)
    lon_col = next((c for c in df.columns if "lon" in c), None)
    if not lat_col or not lon_col:
        raise ValueError(f"Could not find lat/lon columns. Found: {list(df.columns)}")
    df = df.rename(columns={lat_col: "lat", lon_col: "lon"})
    df = df.dropna(subset=["lat", "lon"])
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df = df.dropna(subset=["lat", "lon"])
    print(f"Loaded {len(df)} valid coordinates from {csv_path}")
    return df

def make_filename(index, lat, lon):
    lat_str = f"{lat:.4f}".replace("-", "n")
    lon_str = f"{lon:.4f}".replace("-", "n")
    return f"building_{index:03d}_{lat_str}_{lon_str}.png"

def fetch_all_tiles(csv_path, output_dir, token, zoom):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    df = load_coordinates(csv_path)
    total = len(df)
    success_count = 0
    failed_rows = []
    print(f"\nFetching {total} tiles -> {output_path.resolve()}\n")
    for i, row in enumerate(df.itertuples(), start=1):
        lat, lon = row.lat, row.lon
        filename = make_filename(i, lat, lon)
        out_file = output_path / filename
        if out_file.exists():
            print(f"[{i:3}/{total}] Skipping (exists): {filename}")
            success_count += 1
            continue
        print(f"[{i:3}/{total}] Fetching  {lat:.5f}, {lon:.5f} ...", end=" ", flush=True)
        img = fetch_tile(lat, lon, token, zoom)
        if img:
            img.save(out_file, format="PNG")
            print(f"saved -> {filename}")
            success_count += 1
        else:
            print("FAILED")
            failed_rows.append({"index": i, "lat": lat, "lon": lon})
        time.sleep(RATE_LIMIT_MS / 1000)
    print(f"\nDone. {success_count}/{total} tiles saved to: {output_path.resolve()}")
    if failed_rows:
        failed_df = pd.DataFrame(failed_rows)
        failed_path = output_path / "failed_tiles.csv"
        failed_df.to_csv(failed_path, index=False)
        print(f"  {len(failed_rows)} failures logged -> {failed_path}")
    manifest = df.copy()
    manifest.insert(0, "index", range(1, len(df) + 1))
    manifest["filename"] = [make_filename(i, r.lat, r.lon) for i, r in enumerate(df.itertuples(), start=1)]
    manifest.to_csv(output_path / "manifest.csv", index=False)
    print(f"  Manifest saved -> {output_path / 'manifest.csv'}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--output", default="./tiles")
    parser.add_argument("--token", default=os.environ.get("MAPBOX_TOKEN"))
    parser.add_argument("--zoom", type=int, default=ZOOM_LEVEL)
    args = parser.parse_args()
    if not args.token:
        raise ValueError("No Mapbox token. Use --token or set MAPBOX_TOKEN env variable.")
    fetch_all_tiles(args.csv, args.output, args.token, args.zoom)

if __name__ == "__main__":
    main()
