# EfficientSAM3 EV-M — Sentis runtime recipe (VERIFIED, M1 editor)

> Part of the `sentis-inference` skill. Read together with the core SKILL.md facts.

Promptable segmentation, 2 prompt paths → **4 graphs** (all self-exported, opset 17, triple-parity PASS;
conversion + the export traps = `sentis-model-converter` §4f). Runtime = a Runner + Manager + HUD
module + an editor scene-builder (per SKILL.md demo-scene rules).

## Graphs & I/O
- `image_encoder`: `image[1,3,1008,1008]` → `image_embed[1,256,72,72]`, `high_res_feat0[1,32,288,288]`, `high_res_feat1[1,64,144,144]`
- `decoder` (point/box): `(image_embed, high_res_feat0, high_res_feat1, point_coords[1,N,2] f32, point_labels[1,N] int32)` → `low_res_masks[1,3,288,288]`, `iou[1,3]` (pick best iou)
- `text_encoder`: `input_ids[1,16] int32` → `language_features[16,1,256]`
- `grounding` (text/concept): `(image[1,3,1008,1008], language_features[16,1,256], language_mask[1,16] f32 1=pad)` → `pred_logits[1,200,1]`, `pred_boxes[1,200,4]` cxcywh-norm, `pred_masks[1,200,288,288]`, `presence_logit[1,1]`

## Preprocess / coords / tokenize (C#, parity-critical)
- Image: TextureConverter → `[1,3,1008,1008]` NCHW in [0,1]. **The `2x-1` normalization is BAKED into image_encoder+grounding** (Functional, offline in the scene builder) — do NOT apply it again at runtime.
- Point coords → model 1008 frame: `x/W*1008, y/H*1008`, label int32 = 1 (fg). Box = two corners `[topleft, bottomright]`, labels `{2,3}`.
- Text: BPE tokenize host-side with the **built-in `Unity.InferenceEngine.Tokenization`** on `clip_tokenizer.json` (openai/clip-vit-base-patch32) — reproduces the repo ids. ctx=16, SOT 49406 / EOT 49407, **ZERO-pad (pad id 0 — class-G critical for the mct conv text tower)**. `language_mask = (ids!=0)?0:1` (1=pad).

## Postprocess (C#)
- Point/box: upscale best `low_res_masks[288²]` logits → orig HW, threshold `>0`.
- Text: per query `score = sigmoid(pred_logits) * sigmoid(presence)`; keep `score > threshold` (default 0.5, expose a slider — concept overlap means e.g. "animal" legitimately fires on a person too); boxes cxcywh→xyxy × `[W,H,W,H]`.

## Backends (measured warm-min, per-graph split — SHIPPED)
image_encoder → **GPU** (mild win); decoder → **CPU** (tiny/readback-dominated); text_encoder ~tie; **grounding → GPU** (the bottleneck, GPU-compute-bound, no fallback). Runner uses caller backend for heavy graphs + forces decoder to CPU. Decoder is fed the encoder's readback CPU tensors (cross-backend OK). Measured evidence: `sentis-profiling` measurements §10/§10b.

## Traps
- Decoder bakes `multimask_output=True` (point-optimized); box prompts would be crisper with a `multimask=False` re-export (current box masks valid but low predicted-iou).
- grounding re-runs the vision backbone internally (≈ the full image-encoder cost) → a point+text app pays vision twice; split vision+head to cache if it matters (re-export).
- **UGUI click→image mapping**: a ScreenSpaceOverlay canvas needs a **null** camera for `RectTransformUtility` — passing `Camera.main` makes every click miss (both point & box silently dead).
- GPU bench = ONE `Schedule`/frame in Play (multi-per-Update → reaper NRE that poisons even CPU until domain reload).
- Text path uses MobileCLIP weights = research-only (AMLR) — license-gate commercial ship of the text path.
