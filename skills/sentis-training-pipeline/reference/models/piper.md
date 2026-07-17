# Case file: Piper (VITS) → Korean TTS — VERIFIED

VERIFIED in this project: Korean espeak-G2P TTS fine-tuned from a Piper checkpoint on MPS,
re-exported Sentis-clean, Unity non-silent ORT-matching. This is a **NEW capability
class (TTS/VITS)** not in the STT/detector/SLM taxonomy — read this before touching Piper.
Bundled scripts: `reference/scripts/piper_ft_launch.py` (training launcher) +
`reference/scripts/piper_export_sentis_noise.py` (noise-baking export).

## 1. Model / arch
- **Piper = VITS** acoustic model (`piper1-gpl` repo, PyTorch-Lightning). Text → phonemes (G2P) →
  phoneme ids → VITS (posterior encoder + flow + HiFi-GAN decoder) → 22.05 kHz waveform.
- VITS has a **stochastic duration predictor**: the graph contains `RandomNormalLike` noise. Export
  must handle it (see §5) or Unity output is non-deterministic / buzzy.

## 2. Recipe source
- Vendor recipe = **`piper1-gpl` Lightning CLI**, invoked via the bundled launcher as
  `python piper_ft_launch.py fit --data.* --model.* --trainer.*` (NOT HF Trainer, NOT LoRA — this is a **full fine-tune resumed from a checkpoint**).
- G2P is the contract, and there are TWO valid G2P paths in this project:
  - **espeak** (`--data.espeak_voice "ko"`) → pair with an espeak-based G2P on the C# side.
  - **CharsiuG2P (neural byT5)** narrow-IPA phonemes → needs a TTS RETRAINED on those phonemes
    (`charsiu_piper.onnx`); the two inventories are NOT interchangeable. Default to espeak unless you
    deliberately retrain on Charsiu IPA.

## 3. Data schema + shaping
- Piper dataset = `metadata.csv` (`id|text` or `id|text|speaker`) + `wav/` dir at the model sample rate
  (**22050**), plus a `config.json` (phoneme id map, sample rate, audio params).
- **Korean base**: KSS dataset, espeak-ko phonemized.

## 4. Verified fine-tune command (bundled: `reference/scripts/piper_ft_launch.py`)
```
python3 piper_ft_launch.py fit \
  --data.voice_name <voice> --data.csv_path .../metadata.csv --data.audio_dir .../wav \
  --model.sample_rate 22050 --data.espeak_voice ko --data.config_path <voice>_config.json \
  --data.batch_size 12 --trainer.accelerator mps --trainer.devices 1 --trainer.precision 32 \
  --trainer.max_steps $((BASE_STEP+FT_STEPS)) --ckpt_path <BASE_CKPT>
```
- **Resume from the nearest checkpoint**, not from scratch: KO adapted from the espeak base in ~2000
  steps. precision 32 (MPS), `PYTORCH_ENABLE_MPS_FALLBACK=1`.

## 5. Export → `sentis-model-converter` (bundled: `reference/scripts/piper_export_sentis_noise.py`)
- **The noise-BAKING export (the bundled script) supersedes the earlier plain export.** VITS `RandomNormalLike` must be handled by
  **BAKING a standard-normal noise tensor sliced to the latent T** — NOT by zeroing it. Zeroing turns
  `RandomNormalLike → Sub(X,X)=0`, which pushes VITS off-distribution → buzzy/robotic output. Baked
  real noise = natural, deterministic, Sentis-clean (~819 nodes, 0 unsupported).
- Match the C#-side noise params (0.667 / 1.0 / 0.8) to the baked synth.

## 6. Traps hit (NEW classes — TTS-specific)
- **🔴🔴 Pick the base voice by gender/pitch of the target FIRST — the dominant quality trap.**
  A cross-gender fine-tune (female base → male target) = large F0/formant shift = ROBOTIC output,
  and more steps do NOT fix it (verified to 30k steps); a **gender-matched base** (`hfc_male/medium`)
  converges clean in ~2000–3000 steps. (⚠ the failing chain was also two-hop base→KSS→target vs
  direct — gender is the leading suspect, not a proven sole cause.)
- **G2P↔TTS phoneme contract**: espeak-trained TTS needs espeak G2P at inference; CharsiuG2P narrow-IPA
  needs a Charsiu-retrained TTS. Mixing inventories = wrong phonemes = garbage. (Retraining TTS on the
  neural-G2P phonemes proved the contract can be made to agree without a lossy map.)
- **Zeroed VITS noise** (Class-of-export) — see §5.
- **🔴 MPS infra (cost)**: (a) macOS lacks `setsid` → detach long training via Python double-fork +
  `os.setsid` (a double-fork detach helper); plain background/nohup gets killed at a harness cap.
  (b) tight `pgrep` loops give FALSE "process died" (microsecond checks) → stacked competing trainings
  → OOM/ckpt collisions; verify via `ps`/log after a REAL delay. (c) VITS ckpts are large,
  `save_top_k=-1` fills disk → set `save_top_k` to 1 (only -1 or 1 allowed with `monitor=None`).

## 6½. Infra traps hit on a CLEAN re-run (M1 Pro 32GB, Python 3.13) — Class-F
The `piper1-gpl` PyPI wheel and a naive `pip install -e .` do NOT give a runnable trainer. In order:
- **🔴 torch 2.12 MPS is BROKEN for VITS** — a single training step never completes (24 min wall /
  11 min CPU, 0 steps). **Fix: isolated venv (`--system-site-packages`) with `torch==2.6.0` +
  `torchaudio==2.6.0` + `torchvision==0.21.0`** (must all match, or `torchvision::nms` import dies).
  Measured on 2.6.0: slow first step (MPS kernel warmup), then warm stepping @batch4 fast enough that ~2500
  steps is ~hours, LOCAL-viable. Global torch left untouched so Sentis/other work is unaffected.
  (VITS uses 2 optimizers → `global_step` +2 per batch; don't misread the step counter.)
- **`pip install -e .` builds NO C extensions.** Two are needed: (a) `monotonic_align` — build with
  `python setup.py build_ext --inplace` in `src/piper/train/vits/monotonic_align/`, then copy the
  `core*.so` into a nested `monotonic_align/monotonic_align/` (import is `from .monotonic_align.core`).
  (b) `espeakbridge` — the CMake ExternalProject that compiles espeak-ng from source **FAILS on
  macOS 26 arm64** (espeak-ng-data build step). **Fix: extract `piper/espeakbridge.so` (abi3, so it
  loads on any 3.x) + `piper/espeak-ng-data/` from the prebuilt PyPI wheel `piper-tts==1.4.2`** and
  drop both into `src/piper/`. Keeps the editable full-train tree; skips the broken native build.
- **torch 2.6+ `weights_only=True` default breaks resuming official rhasspy ckpts** (they pickle
  `pathlib.PosixPath`). `add_safe_globals` did NOT cover Lightning's internal load sites → the working
  fix is a launcher that monkeypatches `torch.load` to `weights_only=False` (trusted source) —
  the bundled `piper_ft_launch.py`.
- **Old rhasspy ckpt `hyper_parameters` are Lightning-1.x + carry `sample_bytes`/`gpus`/`tpu_cores`**;
  `LightningCLI._parse_ckpt_path` re-parses them and dies ("Subcommand 'fit' does not accept option
  'model.sample_bytes'"). **Fix: rewrite the ckpt keeping `state_dict`/`loops` but filtering
  `hyper_parameters` to the current `VitsModel.__init__` params** (`base/hfc_female_fixed.ckpt`).
  hfc_female medium arch matches the config.py medium defaults, so `state_dict` loads clean.

## 7. Results
- Korean espeak TTS: ORT+Whisper "안녕하세요 반갑습니다" perfect; Unity Sentis non-silent, ORT-matching.
- An English-mixed G2P pass makes previously-SILENT English words audible;
  muddy words = the ko-finetune's acoustic OOD limit, not G2P.
- **Clean re-run**: full pipeline reproduced on M1 Pro from scratch (KSS 12854 clips @22050,
  gender-matched `hfc_female/medium` base) after clearing the §6½ infra traps; detached full
  fine-tune (~2500 steps, torch 2.6.0 venv) launched clean, ckpt restore + MPS stepping confirmed.
