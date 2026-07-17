# Case file: EfficientSAM3 EV-M — used AS-IS (no fine-tune in this project)

**Status: NOT fine-tuned.** Promptable segmentation deployed with the released jointly-tuned FULL
checkpoint; conversion + runtime fully verified (`sentis-model-converter` §4f,
`sentis-inference/models/efficientsam3.md`).

- 🔴 **Checkpoint pick is the training-adjacent trap**: stage-1 distilled-encoder-only ckpts give
  presence≈0 → zero detections; only the jointly-tuned FULL ckpt works. Verify by loading + a real
  prompt BEFORE planning any adaptation (`sentis-model-scout` §4 segmentation row).
- Fine-tuning a SAM3-class model (multi-stage distillation + joint tuning across point/box/text
  prompt paths) is a research pipeline, not a narrow-task recipe — outside this skill's
  narrow-domain rule. For a custom DETECTION class, fine-tune **RF-DETR** instead (verified,
  `rf-detr.md`) and keep SAM for class-agnostic masks.
- ⚠ License: the text path depends on MobileCLIP weights (Apple research-only); a fine-tuned
  derivative inherits those terms — commercial text-path plans fail at scout Q2 regardless of
  training effort.
