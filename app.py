"""Web demo: upload a photo, detect coffee cherries and classify ripeness.
Uses YOLO weights at models/best.pt if present, otherwise falls back to the HSV method."""
import os, base64
from collections import Counter
import cv2, numpy as np
from flask import Flask, request, render_template_string
from ripeness_hsv import analyze, annotate

WEIGHTS = "models/best.pt"
MODEL = None
if os.path.exists(WEIGHTS):
    from ultralytics import YOLO
    MODEL = YOLO(WEIGHTS)

app = Flask(__name__)
PAGE = """
<!doctype html><meta name=viewport content="width=device-width, initial-scale=1"><title>Coffee Cherry Ripeness Detector</title>
<body style="font-family:sans-serif;max-width:760px;margin:30px auto;padding:0 12px">
<h2>Coffee Cherry Ripeness Detector</h2>
<p>Upload a photo of coffee cherries. The model detects each cherry and labels it unripe, half-ripe, or ripe.</p>
<form method=post enctype=multipart/form-data>
<input type=file name=img accept="image/*" required>
Confidence: <input type=number name=conf value=0.25 min=0.05 max=0.95 step=0.05 style="width:70px">
<button>Detect</button></form>
{% if pic %}<h3>{{summary}}</h3><img src="data:image/jpeg;base64,{{pic}}" style="max-width:100%"><p><small>{{note}}</small></p>{% endif %}
</body>"""

def b64(img):
    return base64.b64encode(cv2.imencode(".jpg", img)[1]).decode()

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        img = cv2.imdecode(np.frombuffer(request.files["img"].read(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return render_template_string(PAGE, pic=None)
        if MODEL is not None:
            conf = float(request.form.get("conf", 0.25))
            r = MODEL.predict(img, conf=conf, imgsz=640, verbose=False)[0]
            counts = Counter(r.names[int(c)] for c in r.boxes.cls)
            summary = ", ".join(f"{n} {k}" for k, n in counts.items()) or "No cherries detected"
            return render_template_string(PAGE, pic=b64(r.plot()), summary=f"{len(r.boxes)} cherries: {summary}" if counts else summary, note="Method: YOLO11 object detection")
        label, ratios, small, _ = analyze(img)
        return render_template_string(PAGE, pic=b64(annotate(small, label, ratios)), summary=label, note="Fallback method: HSV color segmentation (no trained model found)")
    return render_template_string(PAGE, pic=None)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)), debug=False)
