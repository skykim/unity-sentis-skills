#!/usr/bin/env python3
"""Export fine-tuned Piper (VITS) → Sentis-clean ONNX with BAKED standard-normal noise.

VITS infer has two torch.randn sites (StochasticDurationPredictor reverse + flow z_p) that
export as RandomNormalLike. Per the case file (§5): don't leave them stochastic and don't ZERO
them (zeroing -> buzzy). Instead bake ONE fixed standard-normal pool as a graph constant and
SLICE it to the latent T -> deterministic, natural, Sentis-clean. The SAME pool is used for the
torch fixture so torch==ORT==Sentis parity holds on identical noise.
"""
import json, logging, sys
from pathlib import Path
import numpy as np
import torch

logging.basicConfig(level=logging.INFO)
HERE = Path(__file__).parent
CKPT = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "out/lightning_logs/version_2/checkpoints/epoch=2869-step=2500.ckpt")
CFG  = str(HERE / "out/kss_ko.config.json")
OUT  = str(HERE / "out/kss_ko.onnx")
FIX  = str(HERE / "out/kss_ko_fixture.npz")
TEXT = "안녕하세요 반갑습니다"
OPSET = 15

# --- torch.load: official/Lightning ckpts pickle pathlib globals -> weights_only=False ---
_ld = torch.load
torch.load = lambda *a, **k: _ld(*a, **{**k, "weights_only": False})

# --- baked standard-normal noise pool (batch1, up to 256 ch, up to 4096 latent frames) ---
torch.manual_seed(1234)
_BUF = torch.randn(1, 256, 4096)
_real_randn, _real_randn_like = torch.randn, torch.randn_like
def _fake_randn(*size, **kw):
    if len(size) == 1 and isinstance(size[0], (tuple, list)):
        size = tuple(size[0])
    c, t = int(size[-2]), size[-1]
    return _BUF[:1, :c, :t]
def _fake_randn_like(x, **kw):
    return _BUF[:1, :x.shape[1], :x.shape[2]]

from piper.train.vits.lightning import VitsModel
from piper.phonemize_espeak import EspeakPhonemizer
from piper.phoneme_ids import phonemes_to_ids

# --- build real Korean phoneme-id input (piper intersperse convention) ---
cfg = json.load(open(CFG))
id_map = cfg["phoneme_id_map"]
phonemes = EspeakPhonemizer().phonemize("ko", TEXT)[0]
ids = phonemes_to_ids(phonemes, id_map)
print(f"[fixture] '{TEXT}' -> {len(phonemes)} phonemes -> {len(ids)} ids")

seq = torch.LongTensor(ids).unsqueeze(0)
seq_len = torch.LongTensor([seq.size(1)])
scales = torch.FloatTensor([0.667, 1.0, 0.8])  # noise_scale, length_scale, noise_scale_w

# --- model ---
model = VitsModel.load_from_checkpoint(CKPT, map_location="cpu")
mg = model.model_g
mg.eval()
with torch.no_grad():
    mg.dec.remove_weight_norm()

def infer_forward(text, text_lengths, scales, sid=None):
    return mg.infer(text, text_lengths,
                    noise_scale=scales[0], length_scale=scales[1], noise_scale_w=scales[2],
                    sid=sid)[0].unsqueeze(1)
mg.forward = infer_forward

# --- capture torch fixture output UNDER the baked noise (same pool the graph will bake) ---
torch.randn, torch.randn_like = _fake_randn, _fake_randn_like
with torch.no_grad():
    ref = mg(seq, seq_len, scales).cpu().numpy()
print(f"[fixture] torch output audio {ref.shape}  range[{ref.min():.3f},{ref.max():.3f}]")

# --- export (noise stays baked because randn is still patched during trace) ---
Path(OUT).parent.mkdir(parents=True, exist_ok=True)
with torch.no_grad():
    torch.onnx.export(
        mg, (seq, seq_len, scales), OUT, opset_version=OPSET, verbose=False,
        input_names=["input", "input_lengths", "scales"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch", 1: "phonemes"},
                      "input_lengths": {0: "batch"},
                      "output": {0: "batch", 2: "time"}},
    )
torch.randn, torch.randn_like = _real_randn, _real_randn_like
print(f"[export] wrote {OUT}")

# --- fixture for the triple-parity gate (out:: = ORIGINAL torch forward) ---
np.savez(FIX,
         **{"in::input": seq.numpy().astype(np.int64),
            "in::input_lengths": seq_len.numpy().astype(np.int64),
            "in::scales": scales.numpy().astype(np.float32),
            "out::output": ref.astype(np.float32)})
seq.numpy().astype(np.int64).tofile(str(HERE / "out/fx_input.i64"))
scales.numpy().astype(np.float32).tofile(str(HERE / "out/fx_scales.f32"))
ref.astype(np.float32).tofile(str(HERE / "out/fx_output.f32"))
print(f"[fixture] wrote {FIX} (+ raw bytes for Unity)")
