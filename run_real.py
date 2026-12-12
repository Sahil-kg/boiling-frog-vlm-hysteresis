import sys, json, os, time, glob, argparse; sys.path.insert(0, '.')
import numpy as np
from PIL import Image
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/qwen25vl3b"); ap.add_argument("--family", default="S1")
ap.add_argument("--seqs", default="all"); ap.add_argument("--conds", default="iso,full_F,full_B")
ap.add_argument("--px", type=int, default=224); ap.add_argument("--out", default="results/real_S1.jsonl")
ap.add_argument("--tau", type=float, default=0.10); ap.add_argument("--maxsec", type=float, default=1e9)
a = ap.parse_args()
from hysteresis_vlm.qwen_backend import QwenVL, ClipEmb, run_sequence
WORDS = {"circle_square": ("circle", "square", "a circle or a square", "figure"),
         "wide_tall": ("wide", "tall", "wide or tall", "oval"),
         "left_right": ("left", "right", "tilted to the left or to the right", "bar"),
         "red_blue": ("red", "blue", "red or blue", "disc"),
         "cat_dog": ("cat", "dog", "a cat or a dog", "animal")}
def question(meta, swap):
    A, B, _, noun = WORDS[meta["continuum"]]
    x, y = (B, A) if swap else (A, B)
    return f"Is the {noun} in the image {x} or {y}? Reply in one word: '{x}' or '{y}'."
done = set()
if os.path.exists(a.out):
    for l in open(a.out): r = json.loads(l); done.add((r["seq"], r["cond"]))
dirs = sorted(glob.glob(f"data/{a.family}/*/meta.json"))
metas = [json.load(open(p)) for p in dirs]
if a.seqs != "all": metas = [m for m in metas if m["id"] in a.seqs.split(",")]
vm = QwenVL(a.model, px=a.px); clip = None; t_start = time.time()
for m in metas:
    sid = m["id"]; frames = [Image.open(f"data/{a.family}/{sid}/frame_{i:02d}.png") for i in range(21)]
    swap = int(sid.split("_")[-1]) % 2 == 1; q = question(m, swap); A, B = WORDS[m["continuum"]][:2]
    for cond in a.conds.split(","):
        if (sid, cond) in done: continue
        if time.time() - t_start > a.maxsec: print("time budget reached"); sys.exit(0)
        t0 = time.time(); rev = cond.endswith("_B"); base = cond.split("_")[0]
        fr = frames[::-1] if rev else frames
        mode = {"iso": "iso", "full": "full", "img": "img", "txt": "txt", "flip": "flip", "anchor": "full", "hdd": "full"}[base]
        mitig = {"anchor": "anchor", "hdd": "hdd"}.get(base)
        if mitig and clip is None: clip = ClipEmb()
        P, ans = run_sequence(vm, fr, q, (A, B), swap, mode, mitig, clip, tau=a.tau)
        if rev: P, ans = P[::-1], ans[::-1]          # store in ascending-alpha order
        rec = dict(seq=sid, cond=cond, continuum=m["continuum"], labels=[A, B], swapped=swap, alphas=m["alphas"], P=P, answers=ans, sec=time.time() - t0, px=a.px, model=a.model)
        open(a.out, "a").write(json.dumps(rec) + "\n")
        print(f"{sid} {cond} {time.time()-t0:.0f}s P=" + " ".join(f"{p:.2f}" for p in P), flush=True)
