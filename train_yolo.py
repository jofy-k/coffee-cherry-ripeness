"""Train YOLO11 on the coffee cherry dataset.  Usage: python train_yolo.py [--epochs 50]
Tip: use Google Colab (free GPU) if your laptop has no GPU. CPU training is slow."""
import argparse, shutil
from pathlib import Path
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="dataset/data.yaml")
ap.add_argument("--epochs", type=int, default=50)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=16)
a = ap.parse_args()

model = YOLO("yolo11n.pt")  # small pretrained model (transfer learning)
model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, patience=15, project="runs", name="cherry", exist_ok=True)
m = model.val()
print(f"\nmAP50: {m.box.map50:.3f} | mAP50-95: {m.box.map:.3f} | precision: {m.box.mp:.3f} | recall: {m.box.mr:.3f}")
for name, ap50 in zip(m.names.values(), m.box.ap50):
    print(f"  {name}: AP50 = {ap50:.3f}")

best = Path(model.trainer.best)  # works regardless of Ultralytics version
Path("models").mkdir(exist_ok=True)
shutil.copy(best, "models/best.pt")
print(f"Saved models/best.pt. Plots are in {best.parent.parent}")
