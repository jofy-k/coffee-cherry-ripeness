# Proposed Solution: Coffee Cherry Ripeness Detection Using YOLO

**Selected application:** Ripe Cherry Harvesting and Sorting (Coffee Industry, Davao Region)

## Problem
High-value specialty Arabica (e.g., Mt. Apo and BACOFA cooperatives) depends on harvesting only fully ripe red cherries. Unripe and overripe cherries lower cupping scores and market price. Manual sorting is slow, subjective, and inconsistent between pickers.

## Proposed Solution
A web application that detects every coffee cherry in an uploaded photo, draws a bounding box around it, and classifies its ripeness (unripe, half-ripe, ripe). It also reports counts per class (e.g., "14 cherries: 9 ripe, 3 half-ripe, 2 unripe"), which can guide harvest timing.

## Technical Approach
1. **Dataset:** 432 labeled images of coffee cherries on the tree (Kaggle, "Dataset Coffee cherry"), YOLO format, 3 classes. Split 80% train (346) / 20% validation (86).
2. **Model:** YOLO11n (Ultralytics), pretrained on COCO and fine-tuned on the cherry dataset (transfer learning).
3. **Baseline:** classical HSV color segmentation, used for comparison and as a fallback when no trained model is available.
4. **Application:** Flask web app, containerized with Docker and deployed on Hugging Face Spaces. Source code on GitHub.

## Evaluation
mAP@50, mAP@50-95, precision, recall, per-class AP, confusion matrix, and a qualitative comparison against the HSV baseline.

## Expected Impact
Faster and more consistent cherry sorting and harvest planning for smallholder farmers and cooperatives, leading to higher batch quality and better prices.

## Deliverables
Proposal (this document), GitHub repository, deployed web app, demonstration video.
