# VERIFIED: RF-DETR nano (NMS-free object detection) — Sentis triple-parity PASS

> Part of the `sentis-inference` skill. Read together with core SKILL.md. Single-frame detector (no sequence).
> Fine-tuning this on your data = `sentis-training-pipeline` (`reference/models/rf-detr.md`, the full dossier).

`roboflow/rf-detr` nano — **Sentis 2.6 viable, NMS-free, Apache-2.0 (nano–large, commercial-shippable)**.
Verified fine-tuned to detect a custom character and shipped as a base-COCO-vs-fine-tuned comparison demo.

## Graph & I/O contract
- opset 17, input `[1,3,384,384]` f32, outputs `dets [1,300,4]` (cxcywh, **normalized**) +
  `labels [1,300,3]` logits (COCO export = `pred_boxes [1,300,4]` + `pred_logits [1,300,91]`).
- Only non-trivial ops: 2× **GridSample** (deformable attn — Sentis-supported all backends), **TopK +
  GatherElements** (CPU/GPUCompute only — **NOT GPUPixel**). NMS-free.

## Runtime recipe
- Runner peeks outputs **by index** (robust to `pred_boxes/pred_logits[91]` vs `dets/labels[3]` naming).
- Postprocess: **sigmoid** logits → threshold → greedy NMS (dedup only) → **cxcywh→xyxy** × `[W,H,W,H]`.
- 🔴 **Normalization `(x-mean)/std` BAKED into the model** via `Functional.Constant([1,3,1,1])` offline;
  runtime feeds `TextureConverter` [0,1]. 🔴 `TextureConverter` needs `SetCoordOrigin(TopLeft)` (flipY) to
  match top-down training orientation.
- Backend = CPU verified (Unity 6000.4.8f1); GridSample/TopK rule out GPUPixel.

## Parity (🔴 DETR-specific)
- Triple-parity PASS (CPU): Edge A torch↔ORT 1.8e-4; imports 0 errors (benign LayerNorm axis→-1 warnings);
  Edge B ORT↔Sentis functionally identical (fired box/prob diff ~1e-6, count match).
- 🔴 **Judge Edge B on DECODED detections, not raw-tensor maxabs** — the 299 no-object queries diverge freely
  via GridSample rounding (meaningless ~0.36 maxabs). Compare the detections that survive threshold.

## Fine-tune notes carried over (detail → `sentis-training-pipeline`)
- MPS works on M1 (minutes per epoch, nano@384). Export: `RFDETRNano(...).export(opset_version=17, shape=(384,384),
  format="onnx")`. swat = **class channel 1**.
- 🔴 **CHECKPOINT PICK: ship the FULLY-TRAINED checkpoint, NOT best_ema.** val mAP ≠ class-selectivity; EMA
  lags on a noisy small val set. Single-class + REAL negatives DOES give selectivity, but only from a converged
  checkpoint (the converged `best_regular` rejected the negative character and fired confidently on the target; the epoch-0 `best_ema` fired on the negative).
- ⚠ env trap: rfdetr 1.8.3 needs `transformers>=5.1,<6` but optimum-onnx pins `<4.58` → use an isolated venv.
