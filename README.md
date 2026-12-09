---
title: Coffee Cherry Ripeness Detector
emoji: ☕
colorFrom: red
colorTo: yellow
sdk: docker
app_port: 7860
---
# Coffee Cherry Ripeness Detector
YOLO11 object detection that finds coffee cherries in a photo and classifies them as unripe, half-ripe, or ripe. Includes an HSV color-segmentation baseline.

## Run
```
pip install -r requirements.txt
python prepare_data.py --src path/to/kaggle/dataset    # split + data.yaml
python train_yolo.py --epochs 50                       # saves models/best.pt
python app.py                                          # http://127.0.0.1:7860
```
Baseline only: `python ripeness_hsv.py photo.jpg`

See `PROPOSAL.md`, `REPORT.md`, `DEMO_SCRIPT.md`.
Dataset: Kaggle "Dataset Coffee cherry" by harisyunanda.
