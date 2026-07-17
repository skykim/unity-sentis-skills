#!/usr/bin/env python
"""Local macOS openWakeWord 'hey_unity' head trainer (case file: openwakeword.md §6).

Colab won't run on macOS (piper's espeak-phonemizer is Linux-only), so we synth with
macOS `say`, extract features through openWakeWord's OWN frozen front-ends (parity with
the shipped *_fp16.sentis), and train only the tiny DNN classifier head. Export ONNX
opset13 dynamo=False, NO baked ReduceMax (C# BuildWakeWordScoreModel adds it).
"""
import os, subprocess, tempfile, numpy as np
from scipy.io import wavfile
import torch, torch.nn as nn

SR = 16000
WIN = 16          # embedding frames the classifier sees (openWakeWord default)
OUT = os.path.join(os.path.dirname(__file__), "hey_unity.onnx")

VOICES = ["Albert","Aman","Daniel","Fred","Karen","Kathy","Moira","Ralph","Rishi","Samantha","Tara","Tessa"]
RATES  = [130,150,170,190,210,230]
PITCHES= [30,50,70]                       # [[pbas N]]
POS_PHRASE = "hey unity"
NEG_PHRASES = [                            # near-miss + generic negatives
    "hey you need it","hey unit","hey unify","a unity","hey you","unity",
    "hello there friend","okay computer","turn on the lights","what time is it",
    "hey siri","play some music","good morning everyone","stop the timer",
    "hey unicorn","the community","opportunity","you and me",
]

def say_clip(text, voice, rate, pitch):
    """Render one 16kHz mono PCM16 clip, left-padded to 2s (word at the end)."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        wav = f.name
    subprocess.run(["say","-v",voice,"-r",str(rate),"-o",wav,
                    "--data-format=LEI16@16000", f"[[pbas {pitch}]] {text}"],
                   check=True, capture_output=True)
    _, data = wavfile.read(wav); os.unlink(wav)
    if data.ndim > 1: data = data[:,0]
    data = data.astype(np.int16)
    need = 2*SR                                    # >= WIN embedding frames (~2s)
    if len(data) < need: data = np.concatenate([np.zeros(need-len(data),np.int16), data])
    else:                data = data[-need:]
    return data

def gen(phrases, per_voice_variants):
    clips = []
    for ph in phrases:
        for v in VOICES:
            for rate,pitch in per_voice_variants:
                clips.append(say_clip(ph, v, rate, pitch))
    n = min(len(c) for c in clips)
    return np.stack([c[-n:] for c in clips]).astype(np.int16)

def main():
    from openwakeword.utils import AudioFeatures, download_models
    download_models()                              # frozen mel + embedding front-ends
    af = AudioFeatures(device="cpu")

    print("synth positives ...")
    pos_variants = [(r,p) for r in RATES for p in PITCHES]        # 18 per voice
    pos_wav = gen([POS_PHRASE], pos_variants)                    # 12*18 = 216 clips
    print("synth negatives ...")
    neg_variants = [(RATES[i%len(RATES)], PITCHES[i%len(PITCHES)]) for i in range(2)]
    neg_wav = gen(NEG_PHRASES, neg_variants)                     # 18*12*2 = 432 clips

    # features through the FROZEN front-ends; embed_clips REQUIRES int16 (n,samples)
    pos_f = af.embed_clips(pos_wav, batch_size=64)               # (n, F, 96)
    neg_f = af.embed_clips(neg_wav, batch_size=64)
    print("feat shapes", pos_f.shape, neg_f.shape)

    # positive = last 16-frame window (word at end due to left-pad); negatives = all windows
    X_pos = pos_f[:, -WIN:, :]
    def all_windows(f):
        out=[]
        for c in f:
            for s in range(0, c.shape[0]-WIN+1):
                out.append(c[s:s+WIN])
        return np.stack(out)
    X_neg = all_windows(neg_f)
    X = np.concatenate([X_pos, X_neg]).astype(np.float32)
    y = np.concatenate([np.ones(len(X_pos)), np.zeros(len(X_neg))]).astype(np.float32)
    print("dataset", X.shape, "pos", int(y.sum()), "neg", int(len(y)-y.sum()))

    # held-out split BEFORE training (new samples, shuffled index is fine here: distinct clips)
    rng = np.random.default_rng(0); idx = rng.permutation(len(X))
    X,y = X[idx],y[idx]; cut=int(0.8*len(X))
    Xtr,ytr,Xte,yte = X[:cut],y[:cut],X[cut:],y[cut:]

    class Head(nn.Module):                          # openWakeWord default DNN head
        def __init__(s):
            super().__init__()
            s.net = nn.Sequential(nn.Flatten(), nn.Linear(WIN*96,128), nn.ReLU(),
                                  nn.LayerNorm(128), nn.Linear(128,1))
        def forward(s,x): return torch.sigmoid(s.net(x))

    m = Head()
    pos_w = (len(ytr)-ytr.sum())/max(ytr.sum(),1)   # class-weight the rare positive
    opt = torch.optim.Adam(m.parameters(), 1e-4)
    Xtr_t,ytr_t = torch.tensor(Xtr), torch.tensor(ytr)[:,None]
    w = torch.where(ytr_t>0.5, torch.tensor(pos_w), torch.tensor(1.0))
    for ep in range(40):
        m.train(); opt.zero_grad()
        p = m(Xtr_t)
        loss = nn.functional.binary_cross_entropy(p, ytr_t, weight=w)
        loss.backward(); opt.step()
    # held-out eval, separated axes
    m.eval()
    with torch.no_grad(): pt = m(torch.tensor(Xte)).numpy()[:,0]
    pred = pt>=0.5; yb = yte>0.5
    tpr = (pred[yb]).mean() if yb.any() else float('nan')
    fpr = (pred[~yb]).mean() if (~yb).any() else float('nan')
    acc = (pred==yb).mean()
    print(f"HELD-OUT acc={acc:.3f} TPR={tpr:.3f} FPR={fpr:.3f} (n={len(yte)})")

    # export: [batch,16,96] -> score[batch,1], opset13, legacy exporter (no onnxscript), NO ReduceMax
    dummy = torch.randn(1,WIN,96)
    torch.onnx.export(m, dummy, OUT, opset_version=13, dynamo=False,
                      input_names=["input"], output_names=["score"],
                      dynamic_axes={"input":{0:"batch"},"score":{0:"batch"}})
    print("exported", OUT)

if __name__ == "__main__":
    main()
