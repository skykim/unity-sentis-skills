# RF-DETR Nano — synthetic single-object fine-tune (Unity SWAT) — VERIFIED

## 1. Model id + arch constants
- `RFDETRNano` (rfdetr pip pkg; repo roboflow/rf-detr, ICLR 2026). DINOv2 (patch 16, windowed) backbone
  + LW-DETR/Deformable-DETR head. Input **1×3×384×384**. Outputs `dets[1,300,4]` (cxcywh, normalized)
  + `labels[1,300,C]` logits.
- License: Apache-2.0 for nano/small/medium/large (code + weights). XL/2XL = PML 1.0 (commercial review).
- Graph is Sentis-viable: opset 17, **2× GridSample** (deformable attn — Sentis-supported all backends),
  TopK + GatherElements (CPU/GPUCompute only, NOT GPUPixel). No If/Loop/Scan, no com.microsoft. NMS-free.
- fp32 nano ONNX well under the 2 GB inline cap.

## 2. Recipe source
- Vendor pip pkg `rfdetr` (needs extras: `pip install "rfdetr[train,loggers]"`). Docs rfdetr.roboflow.com.
- Dataset = **Roboflow COCO**: `coco/{train,valid,test}/` each with images directly + `_annotations.coco.json`.
  Categories: id 0 = placeholder, id 1 = real class. Head auto-re-inits to dataset class count.

## 3. Data schema + shaping (synthetic, in-engine)
- Single 3D character asset (one FBX + 17 mixamo clips). NO real photos.
- **In-engine domain randomization** (URP, Unity 6, driven by Unity MCP `Unity_RunCommand`): instantiate
  Swat, `clip.SampleAnimation(go, rand_t)` for pose, randomize camera yaw/pitch/dist/FOV, directional
  light, 1–3 instances, optional colored backdrop quad. **Render via
  `RenderPipeline.SubmitRenderRequest(cam, StandardRequest{destination=rt})`** — `camera.Render()` is
  unreliable under URP in edit mode.
- **Tight bbox WITHOUT alpha matte** (URP kills alpha): `smr.BakeMesh(mesh)` per frame → project verts
  with `cam.WorldToScreenPoint(localToWorldMatrix·v)` → min/max screen AABB. Drop instances with
  visFrac<0.35 or tiny area. This is the URP-robust alternative to transparent-cutout compositing.
- 600 frames → COCO (train 480 + 292 offline photometric-aug variants = 772 imgs/1024 boxes; val 90; test 30).
  Offline aug = brightness/contrast/hue/blur/noise/jpeg only (no geometric — rfdetr does flip/scale/color).

## 4. Verified fine-tune (Apple M1 Pro, MPS)
- `RFDETRNano().train(dataset_dir=..., epochs=10, batch_size=4, grad_accum_steps=4, lr=1e-4, device="mps")`
- **MPS works** (GPU used: True), minutes per epoch (nano@384). `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- Traps (class G = env/harness, not architecture):
  - **macOS spawn**: script MUST have `if __name__=="__main__":` + `multiprocessing.freeze_support()`,
    else DataLoader `w.start()` recursively re-executes the module → crash at estimated_stepping_batches.
  - **pytorch-lightning CSVLogger bug**: `_rewrite_with_new_header` raises ValueError when `train/*` keys
    appear after header written; rfdetr hard-wires CSVLogger on (trainer.py:422). Fix = monkeypatch
    `_ExperimentWriter.save` in both `lightning_fabric.loggers.csv_logs` and `pytorch_lightning.loggers.csv_logs`
    to swallow the ValueError (we use console metrics + checkpoints, not the CSV).
- Narrow-task rule confirmed: **1 epoch already reached near-final mAP**; 10 more epochs only nudged it. Don't over-train.

## 5. Verified export incantation (Sentis-ready)
- `RFDETRNano(pretrain_weights="checkpoint_best_ema.pth").export(output_dir=..., opset_version=17,
  shape=(384,384), batch_size=1, dynamic_batch=False, format="onnx")` → `rfdetr-nano.onnx` fp32.
- Do NOT quantize at export (Sentis runtime does Float16/Uint8). Re-scan = PASS.

## 6. Parity + eval
- Held-out (synthetic, same-distribution) mAP high (near-perfect precision).
  ⚠ optimistic — same synthetic distribution; TRUE generalization to real Unity gameplay is UNMEASURED
  until run in-engine. Test-set predict montage (torch) + ONNX-in-onnxruntime montage = identical (22 dets
  on 16 imgs), box-for-box → export certified functionally.
- **I/O contract for sentis-inference**: input RGB normalized mean[.485,.456,.406] std[.229,.224,.225];
  `dets` cxcywh normalized → xyxy×imgSize; `labels` → sigmoid, **swat = channel 1** (verified: decisively separated from the placeholder channel).
  Add light score-threshold/NMS (occasional double box). Backend CPU or GPUCompute (TopK not on GPUPixel).
- Next: sentis-model-converter §7 formal ORT parity (optional; qualitative parity already passed) →
  sentis-inference C# with the contract above.

## 7. Triple-parity — VERIFIED in Sentis 2.6 (Unity 6000.4.8f1, CPU backend)
- **Edge A (torch vs ORT)**: dets maxabs 1.8e-4, labels 1.8e-4 → PASS. Fixture = 1 real test frame,
  anchored on torch `net(x)["pred_boxes"/"pred_logits"]` (== ONNX dets/labels).
- **Edge B (ORT vs Sentis)**: imports with **0 errors** (only benign **Class C′** `LayerNormalization
  axis→-1` warnings — the normalized axis IS the last dim). Raw maxabs looks loose (dets 0.36 / labels 1.27)
  but **mean-abs 1.3e-3 / 3.9e-3** — divergence is ENTIRELY in the 299 no-object background queries
  (unconstrained outputs amplify GridSample sub-pixel rounding). **On the fired detection: box diff 9.2e-7,
  prob diff 9.5e-7, count match (1==1) → functionally identical.** GridSample/deformable-attn works in Sentis.
- ⚠ DETR parity lesson: judge Edge B on DECODED detections (fired queries), NOT raw-tensor maxabs — the
  background queries always diverge freely and that maxabs is meaningless.
- Sentis load idiom (this project): `ModelLoader.Load(ModelAsset)` → `new Worker(model, BackendType.CPU)`
  → `SetInput("input", Tensor<float>(new TensorShape(1,3,384,384), data))` → `Schedule()` →
  `PeekOutput("dets"/"labels").ReadbackAndClone().DownloadToArray()`. Backend CPU/GPUCompute (not GPUPixel: TopK).

## 8. Segmentation variant — export check (RF-DETR-Seg)
- Export with **rfdetr ≥ 1.11.2**. Versions 1.3.0 – 1.11.1 export the mask head as
  `einsum("bchw,bnc->bnhw")`, which Sentis 2.6.1 rewrites with a wrong output transpose → masks
  silently scrambled while dets/labels look right (verified; `sentis-model-converter` §8 class J).
  Always run `scan_onnx.py` on the exported graph — it flags this equation.
- Mask contract + post-processing + parity rule: `sentis-inference/models/rf-detr.md` (Segmentation).
