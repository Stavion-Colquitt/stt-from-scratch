"""Package runs/stt_v2/latest.pt (epoch 40) as hf_export_stt/ and score it on the FULL LibriSpeech dev and test sets,
using only the exported folder (so the published code path is what gets measured).
    set CUDA_VISIBLE_DEVICES=0 ; py -3.12 publish\\export_and_eval.py
"""
import os, sys, json, glob, shutil, time
import torch
from safetensors.torch import save_file

R = r"C:\Users\stavi\Projects\stt-scratch"
OUT = os.path.join(R, "publish", "hf_export_stt")
if os.path.isdir(OUT):
    shutil.rmtree(OUT)
os.makedirs(OUT)
ck = torch.load(os.path.join(R, "runs", "stt_v2", "latest.pt"), map_location="cpu", weights_only=False)
sd = {k: v.contiguous() for k, v in ck["model"].items()}
save_file(sd, os.path.join(OUT, "model.safetensors"), metadata={"format": "pt"})
a = ck["args"]
cfg = {"vocab_size": 256, "n_mels": 80, "d_model": a["d_model"], "num_heads": a["heads"], "ffn_dim": a["ffn"], "num_layers": a["layers"],
       "kernel_size": 31, "sample_rate": 16000, "step": int(ck["step"]), "epoch": int(ck["epoch"]),
       "architecture": "Conformer-CTC, 2x Conv2d stride-2 subsampling, SentencePiece 256 + CTC blank (id 256)"}
json.dump(cfg, open(os.path.join(OUT, "config.json"), "w"), indent=2)
shutil.copy(os.path.join(R, "code", "stt_model.py"), OUT)
shutil.copy(os.path.join(R, "code", "stt_sp256.model"), OUT)
shutil.copy(os.path.join(R, "publish", "transcribe.py"), OUT)
print("exported", cfg, f"{os.path.getsize(os.path.join(OUT, 'model.safetensors')) / 1e6:.1f} MB")

sys.path.insert(0, OUT)
import transcribe as T


def wer_counts(ref, hyp):
    r, h = ref.split(), hyp.split()
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i]
        for j, hw in enumerate(h, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw)))
        prev = cur
    return prev[-1], len(r)


bundle = T.load()
model, sp, mel_tf, dev = bundle
res = {}
for name in ["dev-clean", "dev-other", "test-clean", "test-other"]:
    root = os.path.join(R, "data", "LibriSpeech", name)
    trans = {}
    for tf in glob.glob(os.path.join(root, "*", "*", "*.trans.txt")):
        for line in open(tf, encoding="utf-8"):
            p = line.strip().split(" ", 1)
            if len(p) == 2:
                trans[p[0]] = p[1].lower()
    files = sorted(glob.glob(os.path.join(root, "*", "*", "*.flac")))
    items = [(f, trans[os.path.basename(f)[:-5]]) for f in files if os.path.basename(f)[:-5] in trans]
    wavs = [T.read_audio(f) for f, _ in items]
    order = sorted(range(len(items)), key=lambda i: wavs[i].numel())
    errs = tot = 0; t0 = time.time(); shown = []
    for s in range(0, len(order), 16):
        idx = order[s:s + 16]
        hyps = T.transcribe_batch([wavs[i] for i in idx], model, sp, mel_tf, dev)
        for i, h in zip(idx, hyps):
            e, n = wer_counts(items[i][1], h); errs += e; tot += n
            if len(shown) < 3 and 20 < len(items[i][1]) < 60: shown.append((items[i][1], h))
    res[name] = {"utterances": len(items), "words": tot, "errors": errs, "wer": round(errs / tot, 4), "seconds": round(time.time() - t0)}
    res[name]["examples"] = shown
    print(name, {k: v for k, v in res[name].items() if k != "examples"}, flush=True)
os.makedirs(os.path.join(OUT, "eval"), exist_ok=True)
json.dump({"checkpoint": "runs/stt_v2/latest.pt", "step": cfg["step"], "epoch": cfg["epoch"], "decoding": "greedy CTC, no language model",
           "results": res}, open(os.path.join(OUT, "eval", "results.json"), "w"), indent=1)
print("done")
