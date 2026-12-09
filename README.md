# Coffee Cherry Ripeness Detector

Computer Vision final project. A YOLO11 model detects coffee cherries in a photo and classifies each one as **ripe**, **half-ripe**, or **unripe**, with counts per class. Built for the specialty coffee sector in the Davao Region.

**Live app:** https://huggingface.co/spaces/jopfish/coffee-cherry-ripeness
(runs fully in the browser; the photo never leaves your device)

## Results (validation set, 86 images)
| Metric | Value |
|---|---|
| Precision | 0.574 |
| Recall | 0.742 |
| mAP@50 | 0.690 |
| mAP@50-95 | 0.347 |

Per-class AP@50: ripe 0.833, half-ripe 0.759, unripe 0.478. Plots are in `results/`. Full write-up: `REPORT.pdf`. Proposal: `PROPOSAL.pdf`.

## Project structure
- `web/` - in-browser app (`index.html`, `yolo.js`, `best.onnx`) deployed as a Hugging Face Static Space
- `models/` - trained weights (`best.pt`, `best.onnx`)
- `prepare_data.py` - splits the dataset and creates `data.yaml`
- `train_yolo.py` - trains YOLO11n (run on Google Colab GPU)
- `app.py` - local Flask version of the app (falls back to the HSV baseline if no model is found)
- `ripeness_hsv.py` - classical HSV color-segmentation baseline
- `results/` - confusion matrix, PR curve, training curves, sample predictions

## Run it yourself
```
pip install -r requirements.txt
python prepare_data.py --src path/to/kaggle/dataset
python train_yolo.py --epochs 50
python app.py          # http://127.0.0.1:7860
```
Baseline only: `python ripeness_hsv.py photo.jpg`

## Dataset
Kaggle "Dataset Coffee cherry" by harisyunanda (YOLO format, 3 classes). 432 images with labels were used: 346 train, 86 validation.
