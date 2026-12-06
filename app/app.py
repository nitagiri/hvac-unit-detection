import os
from pathlib import Path
from uuid import uuid4

import requests
from dotenv import load_dotenv
from flask import Flask, render_template, request, url_for
from PIL import Image
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

app = Flask(__name__)

MAPBOX_TOKEN = os.getenv("MAPBOX_TOKEN")
MODEL_PATH = BASE_DIR / "models/improved/hvac_yolov8s_768_best.pt"

UPLOAD_DIR = BASE_DIR / "app/static/uploads"
RESULT_DIR = BASE_DIR / "app/static/results"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

print("APP TOKEN FOUND:", bool(MAPBOX_TOKEN))
print("MODEL PATH:", MODEL_PATH)

model = YOLO(str(MODEL_PATH))


def fetch_map_image(lat, lon, out_path):
    if not MAPBOX_TOKEN:
        return False, "MAPBOX_TOKEN not found in .env"

    try:
        lat_f = float(lat)
        lon_f = float(lon)
    except ValueError:
        return False, "Coordinates must be valid numbers."

    if not (-85.0511 <= lat_f <= 85.0511):
        return False, "Latitude is outside the supported range."

    if not (-180 <= lon_f <= 180):
        return False, "Longitude is outside the supported range."

    url = (
        "https://api.mapbox.com/styles/v1/mapbox/"
        f"satellite-v9/static/{lon_f},{lat_f},19/640x640"
    )

    print("Requesting Mapbox satellite image...")

    try:
        response = requests.get(
            url,
            params={"access_token": MAPBOX_TOKEN},
            timeout=20
        )
    except requests.RequestException:
        return False, "Mapbox request failed."

    print("Mapbox status:", response.status_code)

    if response.status_code != 200:
        return False, (
            f"Mapbox returned status {response.status_code}."
        )

    content_type = response.headers.get("Content-Type", "")

    if not content_type.startswith("image/"):
        return False, "Mapbox did not return an image."

    out_path.write_bytes(response.content)

    return True, "Image fetched successfully."


@app.route("/", methods=["GET", "POST"])
def index():
    result_image = None
    hvac_count = None
    error = None

    if request.method == "POST":
        lat = request.form.get("latitude", "").strip()
        lon = request.form.get("longitude", "").strip()

        if not lat or not lon:
            error = "Please enter both latitude and longitude."
        else:
            image_id = uuid4().hex

            input_path = UPLOAD_DIR / f"{image_id}.png"
            output_path = RESULT_DIR / f"{image_id}.png"

            ok, message = fetch_map_image(
                lat, lon, input_path
            )

            if not ok:
                error = message
            else:
                try:
                    results = model.predict(
                        source=str(input_path),
                        conf=0.15,
            imgsz=768,
            iou=0.70,
                        device="cpu",
                        save=False,
                        verbose=False
                    )

                    result = results[0]
                    boxes = result.boxes

                    hvac_count = (
                        len(boxes) if boxes is not None else 0
                    )

                    plotted = result.plot()
                    plotted_rgb = plotted[:, :, ::-1]

                    Image.fromarray(plotted_rgb).save(
                        output_path
                    )

                    result_image = url_for(
                        "static",
                        filename=f"results/{image_id}.png"
                    )

                    print("Detected HVAC units:", hvac_count)

                except Exception as e:
                    print("Prediction error:", type(e).__name__)
                    error = "HVAC prediction failed."

    return render_template(
        "index.html",
        result_image=result_image,
        hvac_count=hvac_count,
        error=error
    )


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
