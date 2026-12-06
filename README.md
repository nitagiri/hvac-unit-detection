# HVAC Vision — Rooftop HVAC Detection

An AI-powered geospatial web application that identifies and counts rooftop HVAC equipment using satellite imagery and YOLOv8 object detection.

## Overview

HVAC Vision combines computer vision and geospatial technology to automate the identification of rooftop HVAC units. Users enter geographic coordinates, and the application retrieves satellite imagery, performs object detection, and displays annotated results.

## Features

- Geographic coordinate-based location analysis
- Satellite imagery retrieval using Mapbox API
- Automated HVAC detection using YOLOv8
- Bounding box visualization
- Predicted HVAC equipment count
- Downloadable detection images
- Responsive geospatial dashboard
- Animated detection loading screen
- Model performance visualization
- Coordinate validation and error handling

## Application Screenshots

The application includes a geospatial detection dashboard.

## System Architecture

```mermaid
flowchart TD
    A[User enters coordinates] --> B[Flask Web Application]
    B --> C[Mapbox Satellite API]
    C --> D[Satellite Image]
    D --> E[Trained YOLOv8 Model]
    E --> F[HVAC Detection and Counting]
    F --> G[Annotated Image]
    G --> H[Web Dashboard]
    H --> I[Download Results]
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Object Detection | YOLOv8, Ultralytics |
| Deep Learning | PyTorch |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Satellite Imagery | Mapbox API |
| Image Processing | Pillow, OpenCV |
| Version Control | Git, GitHub |

## Model Performance

Multiple YOLOv8 configurations were trained and evaluated
using rooftop HVAC imagery sourced from Roboflow Universe.

### Dataset

- Total images: 143
- Training images: 100
- Validation images: 21
- Test images: 22
- Total annotations: 768
- Detection classes: 1 (HVAC unit)

### Experimental Results

| Metric | Colab YOLOv8s | Roboflow YOLOv8 |
|---|---:|---:|
| Precision | 72.90% | 66.40% |
| Recall | 54.73% | 75.40% |
| mAP@50 | 66.98% | 72.00% |
| F1 Score | 62.52% | 70.60% |

Results were reported by separate evaluation pipelines.
Identical evaluation settings have not been verified.

### Local Application Model

- Architecture: YOLOv8s
- Parameters: Approximately 11.14 million
- Inference resolution: 768 x 768
- Satellite image size: 640 x 640
- Application confidence threshold: 0.15
- Inference device: CPU
- Average benchmark inference time: 0.507 seconds
- Test counting MAE: 2.64 units at confidence 0.40

The Flask application uses the Colab-trained model.
Roboflow results represent a separate training experiment.

### Dataset Attribution

[Rooftop HVAC - Roboflow Universe](https://universe.roboflow.com/mjd9rt-virginia-edu/rooftop-hvac-zubfw)

## Project Structure

```text
hvac-unit-detection/
├── app/
│   ├── app.py
│   ├── templates/
│   │   └── index.html
│   └── static/
│       ├── css/
│       │   └── style.css
│       └── js/
│           └── main.js
├── runs/
│   └── detect/
│       └── train/
│           └── weights/
│               └── best.pt
├── fetch_tiles.py
├── crop_buildings.py
├── label_hvac.py
├── train_local.py
├── dataset.yaml
├── requirements.txt
├── .gitignore
└── README.md
```

## Local Installation

### 1. Clone the repository

```bash
git clone https://github.com/nitagiri/hvac-unit-detection.git
cd hvac-unit-detection
```

### 2. Create a Python environment

Python 3.12 is recommended.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt

```

### 4. Configure Mapbox

Create a `.env` file in the project root.

```env
MAPBOX_TOKEN=your_mapbox_access_token
```

Use your own Mapbox access token. Never commit the `.env` file to GitHub.

### 5. Configure model weights

Place the trained checkpoint at:

`models/improved/hvac_yolov8s_768_best.pt`

Model weights are not included in the new Git commit unless
redistribution permissions have been confirmed.

### 6. Run the application

```bash
python app/app.py
```

Open http://localhost:5000 in your browser.

## How It Works

1. Enter the latitude and longitude of a building.
2. Retrieve satellite imagery through the Mapbox API.
3. Process the image using the trained YOLOv8 model.
4. Identify potential HVAC units and generate bounding boxes.
5. Display the predicted count and annotated image.
6. Download the detection result.

## Potential Applications

- Building inventory analysis
- Facility management
- Infrastructure monitoring
- Geospatial research
- Remote equipment assessment

## Limitations

- Detection accuracy depends on satellite image quality.
- Small or obstructed equipment may be missed.
- False-positive detections may occur.
- Current inference analyzes the entire satellite image rather than an isolated building footprint.
- The application is a research prototype and is not intended for verified equipment inventories.

## Future Improvements

- Building footprint isolation
- Improved training dataset
- Model accuracy optimization
- Batch location analysis
- Interactive geographic map
- Cloud deployment
- API rate limiting and generated image cleanup

## Project Contributions

This project originated as a collaborative computer vision project.

This personal fork extends the original implementation with a redesigned geospatial dashboard, Flask application improvements, coordinate validation, loading animations, and downloadable detection results.

Original collaborative repository:

https://github.com/Praptika123/hvac-unit-detection

## Live Demo

This project is available as a locally runnable research prototype.

## Acknowledgments

- Original project team
- Ultralytics YOLOv8
- Mapbox Satellite Imagery
- Open-source Python community
