# Case file: MobileCLIP2-S0 — used AS-IS (fine-tune pointless under its license)

**Status: NOT fine-tuned, deliberately.** Weights are Apple ML Research TOU (research-only,
non-commercial); **fine-tuned derivative weights inherit those terms**, so a fine-tune can never
ship commercially — training effort would be wasted. Zero-shot use verified in
`sentis-inference/models/mobileclip2.md`.

- Need a tunable/shippable CLIP → start from a permissive base (OpenCLIP ViT-B/32 Apache-2.0, or
  SigLIP) and the open_clip fine-tune recipe; re-run scout Q2 (license, code AND weights) BEFORE
  any data work (SKILL.md §0).
- Class-G reminder for ANY CLIP-family adaptation: the text-tower **padding convention**
  (zero-pad vs eos-pad) is part of the recipe contract — train and infer with the SAME convention,
  and state it in the converter handoff (`sentis-model-converter` §8 class G).
