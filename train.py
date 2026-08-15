from ultralytics import YOLO
import torch

print("="*60)
print("Gel Electrophoresis Training")
print("="*60)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    device = 0
else:
    print("CPU Mode")
    device = "cpu"

model = YOLO("output/yolo11s.pt")

results = model.train(
    data="Data/data.yaml",

    epochs=5,
    imgsz=640,

    batch=8,
    workers=2,

    optimizer="AdamW",

    lr0=0.001,
    lrf=0.01,

    patience=20,

    project="runs",
    name="gel_detector",

    device=device,

    pretrained=True,

    save=True,
    plots=True
)

print("Training Complete")