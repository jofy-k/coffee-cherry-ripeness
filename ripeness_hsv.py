"""Method 1: Classical computer vision (HSV color segmentation). No training or dataset needed."""
import sys, cv2, numpy as np

def analyze(img_bgr):
    img = cv2.resize(img_bgr, (400, int(400 * img_bgr.shape[0] / img_bgr.shape[1])))
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    masks = {
        "ripe (red)":      (((h < 10) | (h > 165)) & (s > 100) & (v > 60)),
        "semi-ripe (yellow/orange)": ((h >= 12) & (h <= 35) & (s > 100) & (v > 80)),
        "unripe (green)":  ((h >= 36) & (h <= 85) & (s > 60) & (v > 40)),
        "overripe (dark)": ((v < 60) & (s > 40)),
    }
    kernel = np.ones((3, 3), np.uint8)
    counts = {}
    for k, m in masks.items():
        m8 = cv2.morphologyEx(m.astype(np.uint8) * 255, cv2.MORPH_OPEN, kernel)
        masks[k] = m8
        counts[k] = int(np.count_nonzero(m8))
    total = sum(counts.values()) or 1
    ratios = {k: c / total for k, c in counts.items()}
    label = max(ratios, key=ratios.get)
    return label, ratios, img, masks

def annotate(img, label, ratios):
    out = img.copy()
    cv2.putText(out, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3)
    cv2.putText(out, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1)
    return out

if __name__ == "__main__":
    path = sys.argv[1]
    img = cv2.imread(path)
    label, ratios, img, _ = analyze(img)
    print("Prediction:", label)
    for k, r in ratios.items():
        print(f"  {k}: {r*100:.1f}%")
    cv2.imwrite("result_hsv.jpg", annotate(img, label, ratios))
    print("Saved result_hsv.jpg")
