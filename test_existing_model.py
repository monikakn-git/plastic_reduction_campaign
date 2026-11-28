import zipfile
import os
from pathlib import Path
from ultralytics import YOLO

project_root = Path(__file__).resolve().parent
root = Path(os.environ.get("WASTE_DATA_DIR", project_root / "data"))
checkpoint = Path(os.environ.get(
    "WASTE_MODEL_PATH", project_root / "artifacts" / "checkpoints" / "yolo11n_best.pt"
))
zip_path = Path(os.environ.get("WASTE_IMAGES_ZIP", root / "images.zip"))
output = Path(os.environ.get("ECOPULSE_YOLO_RUNS_DIR", project_root / "runs" / "detect")) / "existing_model_test"

if not checkpoint.is_file():
    raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
if not zip_path.is_file():
    raise FileNotFoundError(f"Image archive not found: {zip_path}. Set WASTE_IMAGES_ZIP to its location.")

with zipfile.ZipFile(zip_path) as archive:
    image_name = next(
        n for n in archive.namelist()
        if n.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    image_path = root / Path(image_name).name
    image_path.parent.mkdir(parents=True, exist_ok=True)
    image_path.write_bytes(archive.read(image_name))

model = YOLO(str(checkpoint))
print("Checkpoint:", checkpoint)
print("Model classes:", model.names)

results = model.predict(
    source=str(image_path),
    conf=0.25,
    save=True,
    project=str(output.parent),
    name=output.name,
    exist_ok=True
)

for result in results:
    print("Image:", image_path)
    print("Detections:", len(result.boxes))
    for box in result.boxes:
        cls = int(box.cls[0])
        print(model.names[cls], round(float(box.conf[0]), 3))

print("Inference output:", output)
