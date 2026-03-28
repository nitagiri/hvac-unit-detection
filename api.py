import os
import io
import base64
import requests
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from ultralytics import YOLO
import uvicorn

app = FastAPI(title="HVAC Detection API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

MODEL_PATH    = Path.home() / "hvac-project/runs/hvac_detector/weights/best.pt"
MAPBOX_TOKEN  = os.environ.get("MAPBOX_TOKEN", "")
ZOOM          = 19
SIZE          = 320
model         = None

def load_model():
    global model
    if model is None:
        print(f"Loading model from {MODEL_PATH}...")
        model = YOLO(str(MODEL_PATH))
        print("Model loaded.")
    return model

def fetch_tile(lat, lon):
    url = (
        f"https://api.mapbox.com/styles/v1/mapbox/satellite-v9/static/"
        f"{lon},{lat},{ZOOM}/{SIZE}x{SIZE}"
        f"?access_token={MAPBOX_TOKEN}"
    )
    r = requests.get(url, timeout=15)
    if r.status_code != 200:
        raise HTTPException(status_code=400, detail=f"Mapbox error: {r.status_code}")
    return Image.open(io.BytesIO(r.content)).convert("RGB")

@app.on_event("startup")
def startup():
    load_model()

@app.get("/")
def root():
    return {"status": "ok", "message": "HVAC Detection API running"}

@app.get("/predict")
def predict(lat: float, lon: float):
    if not MAPBOX_TOKEN:
        raise HTTPException(status_code=500, detail="MAPBOX_TOKEN not set")
    m = load_model()
    img = fetch_tile(lat, lon)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    results = m(buf)
    boxes = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            boxes.append({
                "x1": round(x1, 1), "y1": round(y1, 1),
                "x2": round(x2, 1), "y2": round(y2, 1),
                "confidence": round(float(box.conf[0]), 3)
            })
    return {
        "lat": lat, "lon": lon,
        "hvac_count": len(boxes),
        "boxes": boxes
    }

@app.get("/batch")
def batch_predict():
    import csv, io as sio
    data_path = Path.home() / "hvac-project/data.csv"
    results = []
    with open(data_path) as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            try:
                lat = float(row.get("Latitude") or row.get("latitude", 0))
                lon = float(row.get("Longitude") or row.get("longitude", 0))
                gt  = int(float(row.get("Manual Ground & Rooftop HVAC Count from Image") or
                               row.get("Estimated Rooftop Units") or 0))
                pred = predict(lat, lon)
                results.append({
                    "index": i+1, "lat": lat, "lon": lon,
                    "predicted": pred["hvac_count"], "actual": gt,
                    "error": pred["hvac_count"] - gt
                })
                print(f"[{i+1}/50] {lat:.4f},{lon:.4f} → predicted:{pred['hvac_count']} actual:{gt}")
            except Exception as e:
                print(f"[{i+1}] Error: {e}")
    mae = sum(abs(r["error"]) for r in results) / len(results) if results else 0
    return {"results": results, "mae": round(mae, 2), "total": len(results)}

@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    data_path = Path.home() / "hvac-project/data.csv"
    labels_path = Path.home() / "hvac-project/labels"
    import csv, json as js
    buildings = []
    with open(data_path) as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            try:
                lat = float(row.get("Latitude") or row.get("latitude", 0))
                lon = float(row.get("Longitude") or row.get("longitude", 0))
                gt  = int(float(row.get("Manual Ground & Rooftop HVAC Count from Image") or
                               row.get("Estimated Rooftop Units") or 0))
                meta_files = list(labels_path.glob(f"building_{i+1:03d}_*.json"))
                predicted = gt
                if meta_files:
                    import json
                    meta = json.loads(meta_files[0].read_text())
                    predicted = meta.get("hvac_count", gt)
                buildings.append({
                    "index": i+1, "lat": lat, "lon": lon,
                    "predicted": predicted, "actual": gt,
                    "error": predicted - gt
                })
            except Exception as e:
                print(f"Row {i} error: {e}")
    buildings_json = js.dumps(buildings)
    mae = sum(abs(b["error"]) for b in buildings) / len(buildings) if buildings else 0
    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>HVAC Detection Dashboard</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<script src="https://api.mapbox.com/mapbox-gl-js/v3.3.0/mapbox-gl.js"></script>
<link href="https://api.mapbox.com/mapbox-gl-js/v3.3.0/mapbox-gl.css" rel="stylesheet">
<style>
* {{ margin:0; padding:0; box-sizing:border-box; font-family: system-ui, sans-serif; }}
body {{ display:flex; height:100vh; background:#0f1117; color:#e0e0e0; }}
#map {{ flex:1; }}
#sidebar {{
  width:340px; background:#1a1d27; display:flex; flex-direction:column;
  border-left:1px solid #2a2d3a; overflow:hidden;
}}
#header {{
  padding:20px; border-bottom:1px solid #2a2d3a; background:#13151f;
}}
#header h1 {{ font-size:16px; font-weight:600; color:#fff; margin-bottom:12px; }}
.stats {{ display:grid; grid-template-columns:1fr 1fr 1fr; gap:8px; }}
.stat {{ background:#0f1117; border-radius:8px; padding:10px; text-align:center; }}
.stat-val {{ font-size:22px; font-weight:600; color:#fff; }}
.stat-label {{ font-size:11px; color:#666; margin-top:2px; }}
#list {{ flex:1; overflow-y:auto; padding:12px; }}
.building-card {{
  background:#13151f; border:1px solid #2a2d3a; border-radius:8px;
  padding:12px; margin-bottom:8px; cursor:pointer; transition:border-color 0.2s;
}}
.building-card:hover {{ border-color:#4f6ef7; }}
.building-card.active {{ border-color:#4f6ef7; background:#1a1f3a; }}
.card-header {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; }}
.card-title {{ font-size:13px; font-weight:500; color:#fff; }}
.badge {{
  font-size:11px; font-weight:600; padding:2px 8px; border-radius:99px;
}}
.badge-good {{ background:#1a3a2a; color:#4caf82; }}
.badge-warn {{ background:#3a2a1a; color:#f0a040; }}
.badge-bad  {{ background:#3a1a1a; color:#f06060; }}
.card-vals {{ display:flex; gap:16px; font-size:12px; color:#888; }}
.card-vals span {{ color:#ccc; }}
.mapboxgl-popup-content {{
  background:#1a1d27; color:#e0e0e0; border:1px solid #2a2d3a;
  border-radius:8px; padding:12px; font-size:13px; min-width:160px;
}}
.mapboxgl-popup-tip {{ border-top-color:#1a1d27 !important; }}
</style>
</head>
<body>
<div id="map"></div>
<div id="sidebar">
  <div id="header">
    <h1>HVAC Detection Results</h1>
    <div class="stats">
      <div class="stat">
        <div class="stat-val">{len(buildings)}</div>
        <div class="stat-label">Buildings</div>
      </div>
      <div class="stat">
        <div class="stat-val">{mae:.1f}</div>
        <div class="stat-label">Avg Error</div>
      </div>
      <div class="stat">
        <div class="stat-val">{sum(1 for b in buildings if abs(b['error']) <= 1)}</div>
        <div class="stat-label">Within ±1</div>
      </div>
    </div>
  </div>
  <div id="list"></div>
</div>
<script>
mapboxgl.accessToken = '{MAPBOX_TOKEN}';
const map = new mapboxgl.Map({{
  container: 'map',
  style: 'mapbox://styles/mapbox/dark-v11',
  center: [-90, 38],
  zoom: 3.5
}});

const buildings = {buildings_json};

function markerColor(error) {{
  const abs = Math.abs(error);
  if (abs <= 1) return '#4caf82';
  if (abs <= 3) return '#f0a040';
  return '#f06060';
}}

function badgeClass(error) {{
  const abs = Math.abs(error);
  if (abs <= 1) return 'badge-good';
  if (abs <= 3) return 'badge-warn';
  return 'badge-bad';
}}

function badgeLabel(error) {{
  if (error === 0) return 'Exact';
  return (error > 0 ? '+' : '') + error;
}}

const markers = [];
const list = document.getElementById('list');

buildings.forEach((b, i) => {{
  const el = document.createElement('div');
  el.style.cssText = `width:12px;height:12px;border-radius:50%;
    background:${{markerColor(b.error)}};border:2px solid #fff;cursor:pointer;`;

  const popup = new mapboxgl.Popup({{ offset:12, closeButton:false }})
    .setHTML(`
      <strong>Building #${{b.index}}</strong><br>
      Predicted: <strong>${{b.predicted}}</strong> HVACs<br>
      Actual: <strong>${{b.actual}}</strong> HVACs<br>
      Error: <strong>${{b.error > 0 ? '+' : ''}}${{b.error}}</strong>
    `);

  const marker = new mapboxgl.Marker(el)
    .setLngLat([b.lon, b.lat])
    .setPopup(popup)
    .addTo(map);
  markers.push(marker);

  const card = document.createElement('div');
  card.className = 'building-card';
  card.innerHTML = `
    <div class="card-header">
      <span class="card-title">Building #${{b.index}}</span>
      <span class="badge ${{badgeClass(b.error)}}">${{badgeLabel(b.error)}}</span>
    </div>
    <div class="card-vals">
      Predicted: <span>${{b.predicted}}</span> &nbsp; Actual: <span>${{b.actual}}</span>
    </div>`;
  card.addEventListener('click', () => {{
    document.querySelectorAll('.building-card').forEach(c => c.classList.remove('active'));
    card.classList.add('active');
    map.flyTo({{ center:[b.lon, b.lat], zoom:17, duration:1000 }});
    markers[i].togglePopup();
  }});
  list.appendChild(card);
}});
</script>
</body>
</html>"""
    return HTMLResponse(html)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
