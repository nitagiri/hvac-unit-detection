import os
from pathlib import Path

import requests
from dotenv import load_dotenv
from flask import Flask, render_template, request
from PIL import Image
from ultralytics import YOLO

load_dotenv()

app = Flask(__name__)

MAPBOX_TOKEN = os.getenv("MAPBOX_TOKEN")
MODEL_PATH = "runs/detect/train/weights/best.pt"

UPLOAD_DIR = Path("app/static/uploads")
RESULT_DIR = Path("app/static/results")

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

print("APP TOKEN FOUND:", bool(MAPBOX_TOKEN))
print("MODEL PATH:", MODEL_PATH)

model = YOLO(MODEL_PATH)


def fetch_map_image(lat, lon, out_path):
if not MAPBOX_TOKEN:
return False, "MAPBOX_TOKEN not found in .env"

try:
lat_f = float(lat)
lon_f = float(lon)
except ValueError:
return False, "Latitude and longitude must be valid numbers."

url = (
f"https://api.mapbox.com/styles/v1/mapbox/satellite-v9/static/"
f"{lon_f},{lat_f},19/640x640?access_token={MAPBOX_TOKEN}"
)

print("REQUEST URL:", url)

try:
response = requests.get(url, timeout=20)
except requests.RequestException as e:
print("REQUEST ERROR:", str(e))
return False, f"Request failed: {e}"

print("STATUS:", response.status_code)
content_type = response.headers.get("Content-Type", "")
print("CONTENT-TYPE:", content_type)

if response.status_code != 200:
preview = response.text[:300] if response.text else "No response text"
print("ERROR RESPONSE:", preview)
return False, f"Mapbox returned status {response.status_code}: {preview}"

if not content_type.startswith("image/"):
preview = response.text[:300] if response.text else "Non-image response"
print("NON-IMAGE RESPONSE:", preview)
return False, "Mapbox did not return an image."

with open(out_path, "wb") as f:
f.write(response.content)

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
return render_template(
"index.html",
error=error,
result_image=result_image,
hvac_count=hvac_count,
)

input_path = UPLOAD_DIR / "input.png"
output_path = RESULT_DIR / "result.png"

ok, message = fetch_map_image(lat, lon, input_path)
if not ok:
error = message
return render_template(
"index.html",
error=error,
result_image=result_image,
hvac_count=hvac_count,
)

try:
results = model.predict(
source=str(input_path),
conf=0.1,
save=False,
verbose=False,
)

result = results[0]
boxes = result.boxes
hvac_count = len(boxes) if boxes is not None else 0

plotted = result.plot()
plotted_rgb = plotted[:, :, ::-1]
Image.fromarray(plotted_rgb).save(output_path)

result_image = "static/results/result.png"

except Exception as e:
print("PREDICTION ERROR:", str(e))
error = f"Prediction failed: {e}"

return render_template(
"index.html",
result_image=result_image,
hvac_count=hvac_count,
error=error,
)


if __name__ == "__main__":
app.run(host="0.0.0.0", port=5001, debug=True)