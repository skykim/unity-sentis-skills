# VERIFIED: YOLOv10n (NMS-free) — smoke-tested in this project (Sentis 2.6)

> Part of the `sentis-inference` skill. Read together with the core SKILL.md facts.

YOLOv10 is NMS-free → **no Functional.NMS needed**. Self-exported from Ultralytics
(`opset=17, dynamic=False`) imports with 0 errors (only benign attribute warnings:
MaxPool ceil_mode / Resize cubic_coeff_a defaulted).
- Output tensor shape: **`(1, 300, 6)`**, 300 candidate slots sorted by score desc.
- Each row 6 cols = **`[x1, y1, x2, y2, score, classId]`**; box coords in **pixel space
  of the 640×640 input** (NOT normalized 0..1); `classId` is a float-encoded COCO index.
- Decode: `for r in 300: if output[0,r,4] >= threshold: rect=(x1,y1,x2,y2) in 640-space,
  scale to display; class = (int)output[0,r,5]`. No NMS, no centersToCorners matrix.
- Input: `new Tensor<float>(new TensorShape(1,3,640,640))` + `TextureConverter.ToTensor`
  (NCHW). Worker `GPUCompute`. (YOLOv8/11 differ: output `(1,84,8400)` xywh+80 scores,
  need NMS baking — see SKILL.md "Model editing — Functional API".)
