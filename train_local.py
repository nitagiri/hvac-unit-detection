from ultralytics import YOLO
from pathlib import Path
import yaml

project_dir = Path.home() / "hvac-project"

dataset_yaml = project_dir / "dataset_local.yaml"
yaml_content = {
    "path": str(project_dir),
    "train": "cropped",
    "val": "cropped",
    "nc": 1,
    "names": {0: "hvac"}
}
dataset_yaml.write_text(yaml.dump(yaml_content))

label_dir = project_dir / "labels"
image_dir = project_dir / "cropped"

for img in image_dir.glob("building_*.png"):
    label = label_dir / img.with_suffix(".txt").name
    if label.exists():
        import shutil
        shutil.copy(label, image_dir / label.name)

print("Starting YOLOv8n training...")
print(f"Images: {len(list(image_dir.glob('*.png')))}")
print(f"Labels: {len(list(image_dir.glob('*.txt')))}")

model = YOLO("yolov8n.pt")

results = model.train(
    data=str(dataset_yaml),
    epochs=50,
    imgsz=320,
    batch=8,
    name="hvac_detector",
    project=str(project_dir / "runs"),
    patience=10,
    save=True,
    verbose=True,
)

best_map = results.results_dict.get("metrics/mAP50(B)", "N/A")
print(f"\nTraining complete!")
print(f"Best mAP50: {best_map}")
print(f"Best weights: {project_dir}/runs/hvac_detector/weights/best.pt")
