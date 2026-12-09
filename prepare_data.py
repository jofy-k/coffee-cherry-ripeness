"""Split the Kaggle dataset into train/val and create data.yaml for YOLO.
Usage: python prepare_data.py --src path/to/downloaded/dataset
(src should contain the images (.jpg), the labels (.txt) and classes.txt, in any subfolders)"""
import argparse, random, shutil
from pathlib import Path

EN = {"matang": "ripe", "setengah matang": "half-ripe", "tidak matang": "unripe"}  # Indonesian -> English
ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", default="dataset")
ap.add_argument("--val", type=float, default=0.2)
a = ap.parse_args()
src, out = Path(a.src), Path(a.out)

classes_file = next(src.rglob("classes.txt"))
names = [EN.get(l.strip().lower(), l.strip()) for l in classes_file.read_text(encoding="utf-8").splitlines() if l.strip()]
labels = {p.stem: p for p in src.rglob("*.txt") if p.name != "classes.txt"}
images = [p for p in src.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.stem in labels]
print(f"Found {len(images)} image/label pairs, classes: {names}")
assert images, "No image/label pairs found. Check --src path."

random.seed(42); random.shuffle(images)
n_val = int(len(images) * a.val)
for i, img in enumerate(images):
    split = "val" if i < n_val else "train"
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    shutil.copy(img, out / "images" / split / img.name)
    shutil.copy(labels[img.stem], out / "labels" / split / (img.stem + ".txt"))

yaml = f"train: images/train\nval: images/val\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names))
(out / "data.yaml").write_text(yaml)
print(f"train: {len(images)-n_val}, val: {n_val}\nWrote {out/'data.yaml'}")
