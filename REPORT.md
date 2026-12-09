# Coffee Cherry Ripeness Detection Using YOLO and Computer Vision
**Course:** Computer Vision | **Industry:** Specialty Coffee, Davao Region

## 1. Problem
Specialty Arabica quality depends on harvesting fully ripe red cherries. Unripe and overripe cherries lower cupping scores. Manual sorting is slow and inconsistent.

## 2. Objectives
1. Detect individual coffee cherries in photos taken on the tree.
2. Classify each cherry as unripe, half-ripe, or ripe.
3. Compare a deep learning detector (YOLO11) with a classical HSV baseline.
4. Deploy the system as a web app.

## 3. Dataset
Kaggle "Dataset Coffee cherry" (harisyunanda): 432 usable labeled images of cherries captured on coffee trees in real plantations, annotated with bounding boxes in YOLO format. Classes: ripe (Matang), half-ripe (Setengah Matang), unripe (Tidak Matang). Split 80/20 into train (346 images) and validation (86 images), seed 42.

## 4. Methodology
**Baseline (HSV segmentation).** Blur, convert to HSV, mask red/yellow/green/dark ranges, morphological opening, classify by dominant color share. Gives one label per image, no localization.

**YOLO11n detection.** Pretrained YOLO11n fine-tuned on the dataset: 50 epochs, image size 640, batch 16, early stopping (patience 15), default Ultralytics augmentation (mosaic, flips, HSV jitter, scaling).

**Deployment.** Flask app loads `models/best.pt`, runs inference, draws boxes, and reports counts. Docker image deployed on Hugging Face Spaces.

## 5. Results
Results on the 86-image validation set:

| Metric | Value |
|---|---|
| Precision | 0.574 |
| Recall | 0.742 |
| mAP@50 | 0.690 |
| mAP@50-95 | 0.347 |

| Class | AP@50 |
|---|---|
| ripe | 0.833 |
| half-ripe | 0.759 |
| unripe | 0.478 |

Figures: `results/confusion_matrix.png`, `PR_curve.png`, `results.png`, and a few `val_batch*_pred.jpg` sample predictions.

## 6. Discussion
- YOLO localizes and counts each cherry; the HSV baseline only gives one label per image and fails with shadows, glare, and mixed ripeness.
- Expected confusion is between neighboring stages (half-ripe vs ripe, half-ripe vs unripe) since ripeness is a gradual color change.
- Ripe cherries are detected best (AP50 0.833) because red is visually distinct. Unripe is weakest (AP50 0.478): green cherries blend with green leaves and branches, and the dataset is small.
- Recall (0.742) is higher than precision (0.574): the model finds most cherries but also produces some false detections, which a larger dataset and higher confidence threshold would reduce.

## 7. Limitations and Future Work
Only 432 images and 3 classes; no overripe class; lighting and camera variation in the field; no mobile deployment yet. Future work: add overripe and defect classes, collect Davao-specific images, export to TFLite/ONNX for offline phone use, and link counts to harvest records.

## 8. Conclusion
Object detection gives a practical way to estimate cherry ripeness distribution from a single photo, supporting better harvest timing for Davao specialty coffee farmers.

## 9. Reference
Dataset: "Dataset Coffee cherry," harisyunanda, Kaggle. Model: Ultralytics YOLO11.
