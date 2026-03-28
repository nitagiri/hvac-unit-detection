import os
import csv
import requests
from dotenv import load_dotenv

load_dotenv()

MAPBOX_TOKEN = os.getenv("MAPBOX_TOKEN")
STYLE = "mapbox/satellite-v9"

INPUT_CSV = "data/raw/coordinates.csv"
OUTPUT_DIR = "data/tiles"

ZOOM = 18
SIZE = "512x512"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def download_tile(lat, lon, idx):
    url = f"https://api.mapbox.com/styles/v1/{STYLE}/static/{lon},{lat},{ZOOM}/{SIZE}?access_token={MAPBOX_TOKEN}"
    print("USING URL:", url)

    response = requests.get(url)

    if response.status_code == 200:
        filename = os.path.join(OUTPUT_DIR, f"{idx}.png")
        with open(filename, "wb") as f:
            f.write(response.content)
        print(f"Saved {filename}")
    else:
        print(f"Failed for {lat},{lon} with status {response.status_code}")
        print(response.text)

def main():
    with open(INPUT_CSV, "r") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            lat = row["Latitude"]
            lon = row["Longitude"]
            download_tile(lat, lon, i)

if __name__ == "__main__":
    main()