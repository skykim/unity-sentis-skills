#!/usr/bin/env python
"""Retrain hey_unity on STREAMING features (fixes the batch-vs-streaming Class B/C gap).
Features are extracted exactly as inference computes them (mel per 1280-chunk, /10+2,
76-frame window, 1 emb/chunk). Positives = every 16-frame window that fully CONTAINS the
phrase (alignment augmentation); negatives = all windows of negative phrases. Export ONNX."""
import os, subprocess, tempfile, numpy as np
from scipy.io import wavfile
import onnxruntime as ort, torch, torch.nn as nn

HERE=os.path.dirname(os.path.abspath(__file__)); SR=16000; CHUNK=1280; WIN=16
import openwakeword as _oww
RES=os.path.join(os.path.dirname(_oww.__file__),"resources/models")  # resolved from the installed package
mel=ort.InferenceSession(f"{RES}/melspectrogram.onnx"); MEL_IN=mel.get_inputs()[0].name
emb=ort.InferenceSession(f"{RES}/embedding_model.onnx"); EMB_IN=emb.get_inputs()[0].name
OUT=os.path.join(HERE,"hey_unity.onnx")

VOICES=["Albert","Aman","Daniel","Fred","Karen","Kathy","Moira","Ralph","Rishi","Samantha","Tara","Tessa"]
RATES=[150,175,200]; PITCHES=[40,55]
NEG=["hello there friend","okay computer","turn on the lights","what time is it","hey siri",
     "play some music","good morning","stop the timer","hey unicorn","the community","opportunity",
     "hey you need it","hey unit","a united team","you and me","how are you","open the door","thank you"]

def say_raw(text,voice,rate,pitch):
    with tempfile.NamedTemporaryFile(suffix=".wav",delete=False) as f: w=f.name
    subprocess.run(["say","-v",voice,"-r",str(rate),"-o",w,"--data-format=LEI16@16000",f"[[pbas {pitch}]] {text}"],
                   check=True,capture_output=True)
    _,d=wavfile.read(w); os.unlink(w)
    if d.ndim>1: d=d[:,0]
    return d.astype(np.int16)

PRIME=np.zeros(int(2.0*SR),np.int16)   # 2s silence flushes the ones/zeros seed before real frames

def stream_feats(phrase_int16):
    """Return (features[T,96], phrase_frame_range) for prime+lead+phrase+trail, streaming path."""
    lead=np.zeros(int(0.3*SR),np.int16); trail=np.zeros(int(1.6*SR),np.int16)
    audio=np.concatenate([PRIME,lead,phrase_int16,trail])
    p0=len(PRIME)+len(lead); p1=p0+len(phrase_int16)                 # phrase sample span
    mel_buf=np.ones((76,32),np.float32); feats=[]; raw=np.zeros(0,np.int16)
    for i in range(len(audio)//CHUNK):
        raw=np.concatenate([raw,audio[i*CHUNK:(i+1)*CHUNK]])
        seg=raw[-(CHUNK+480):]
        m=np.squeeze(mel.run(None,{MEL_IN:seg.astype(np.float32)[None,:]})[0],axis=(0,1))/10.0+2.0
        mel_buf=np.vstack([mel_buf,m])[-10*97:]
        feats.append(emb.run(None,{EMB_IN:mel_buf[-76:][None,:,:,None].astype(np.float32)})[0].reshape(96))
    feats=np.array(feats,np.float32)
    return feats, (p0//CHUNK, int(np.ceil(p1/CHUNK)))

def windows(feats):  # all contiguous 16-frame windows, with the end-chunk index of each
    return [(e, feats[e-WIN+1:e+1]) for e in range(WIN-1, len(feats))]

def main():
    print("extracting streaming features ...")
    X_pos=[]; X_neg=[]
    for v in VOICES:
        for r in RATES:
            for p in PITCHES:
                f,(f0,f1)=stream_feats(say_raw("hey unity",v,r,p))
                for e,w in windows(f):
                    s=e-WIN+1
                    if s<=f0 and e>=f1: X_pos.append(w)      # window fully contains the phrase
                    elif e<f0-2 or s>f1+2: X_neg.append(w)   # clearly-outside windows = own negatives
    for v in VOICES[:6]:
        for ph in NEG:
            f,_=stream_feats(say_raw(ph,v,175,50))
            for _,w in windows(f)[8:]: X_neg.append(w)       # skip seed-flush region
    X_pos=np.array(X_pos,np.float32); X_neg=np.array(X_neg,np.float32)
    # cap negatives ~3x positives to keep it balanced
    if len(X_neg)>3*len(X_pos):
        idx=np.random.default_rng(0).choice(len(X_neg),3*len(X_pos),replace=False); X_neg=X_neg[idx]
    X=np.concatenate([X_pos,X_neg]); y=np.concatenate([np.ones(len(X_pos)),np.zeros(len(X_neg))]).astype(np.float32)
    print("dataset",X.shape,"pos",len(X_pos),"neg",len(X_neg))

    rng=np.random.default_rng(0); idx=rng.permutation(len(X)); X,y=X[idx],y[idx]; cut=int(0.85*len(X))
    Xtr,ytr,Xte,yte=X[:cut],y[:cut],X[cut:],y[cut:]

    class Head(nn.Module):
        def __init__(s):
            super().__init__()
            s.net=nn.Sequential(nn.Flatten(),nn.Linear(WIN*96,128),nn.ReLU(),nn.LayerNorm(128),nn.Linear(128,1))
        def forward(s,x): return torch.sigmoid(s.net(x))
    m=Head(); opt=torch.optim.Adam(m.parameters(),1e-4)
    Xt,yt=torch.tensor(Xtr),torch.tensor(ytr)[:,None]
    pw=(len(ytr)-ytr.sum())/max(ytr.sum(),1); w=torch.where(yt>0.5,torch.tensor(pw),torch.tensor(1.0))
    for ep in range(60):
        m.train(); opt.zero_grad(); loss=nn.functional.binary_cross_entropy(m(Xt),yt,weight=w); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad(): pt=m(torch.tensor(Xte)).numpy()[:,0]
    pred=pt>=0.5; yb=yte>0.5
    print(f"HELD-OUT acc={(pred==yb).mean():.3f} TPR={pred[yb].mean():.3f} FPR={pred[~yb].mean():.3f} (n={len(yte)})")
    torch.onnx.export(m,torch.randn(1,WIN,96),OUT,opset_version=13,dynamo=False,
                      input_names=["input"],output_names=["score"],
                      dynamic_axes={"input":{0:"batch"},"score":{0:"batch"}})
    print("exported",OUT)

if __name__=="__main__": main()
