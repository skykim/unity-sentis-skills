# Case file: YOLOv10n → custom 'enemy' class — VERIFIED (high val mAP, live-feasible)

VERIFIED in this project: Ultralytics fine-tune on Unity-synthesized data, re-exported, Sentis-verified,
Play-verified (base COCO sees a modest-confidence person; FT detects the custom class with high confidence on the same frame).

## 1. Model / arch
- `yolov10n.pt` (COCO pretrained). **Keep YOLOv10n specifically**: it is **NMS-free**, output shape
  `(1, 300, 6)` → the existing detector runner/decode is drop-in with no C# NMS change.
- Single output class: `enemy`.

## 2. Recipe source
- **Ultralytics is the vendor recipe** — `from ultralytics import YOLO; YOLO("yolov10n.pt").train(...)`.
  Do not hand-roll a detector training loop.

## 3. Data schema + shaping
- Standard YOLO format: images + `.txt` label files (class cx cy w h, normalized) + `data.yaml`
  manifest (`train:`/`val:` paths, `names:`).
- Data source here = **Unity-synthesized** frames of the Mixamo "Amy" character (viewpoint/lighting
  varied in-engine → cheap, diverse, no manual labeling). Synthetic-data pipeline is a first-class
  option for binary-outcome demos.

## 4. Verified fine-tune command
- `model.train(data=data.yaml, epochs=80, imgsz=640, batch=16, device="mps", patience=25,
  hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, fliplr=0.5, mosaic=1.0, close_mosaic=10)`.
- Light augment (synthetic data already varied). Best weights → `runs/enemy_v10n/weights/best.pt`.
- **Live-demo feasible**: small CV model on hundreds of images = minutes on one GPU / Apple MPS.

## 5. Export → `sentis-model-converter`
- Export with **`nms=False`** (YOLOv10 is already NMS-free; keep the raw `(1,300,6)` head). Any NMS
  stays baked in C#/`.sentis` on the Unity side, never in the graph. Unity's official
  `unity/sentis-YOLOv8n` uses this same drop-in approach.

## 6. Traps hit (by taxonomy class)
- Minimal — CV detectors are the clean case. Only watch: keep the NMS-free head (don't let an exporter
  bake NMS/`NonMaxSuppression` in), and match `imgsz`/letterbox to what the runner feeds.

## 7. Results
- **High val mAP** on the single 'enemy' class (re-run the eval for current numbers). Deployed FT weights ≠ COCO backup.
- Play-verified: on the identical captured RT frame, base COCO detects only a modest-confidence
  `person`; FT detects the custom class with high confidence.
