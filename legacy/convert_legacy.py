"""Convert the first-round Qwen2.5-VL-3B results (legacy/run_real.py, 224 px, Apple M1 Pro / MPS)
to the run_experiment.py schema so evaluate.py can score them.

  python legacy/convert_legacy.py   ->  results/qwen3b_224_legacy.jsonl
"""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAP = {"iso": ("A4", "none"), "full": ("A0", "none"), "img": ("A1", "none"), "txt": ("A2", "none"),
       "flip": ("A3", "none"), "anchor": ("A0", "anchor"), "hdd": ("A0", "hdd")}
SRC = [("results/real_S1.jsonl", 0.10), ("results/real_S1_tau003.jsonl", 0.03), ("results/real_S2.jsonl", 0.10)]
out, seen = [], set()
for path, tau in SRC:
    for line in open(os.path.join(ROOT, path)):
        r = json.loads(line)
        base, _, order = r["cond"].partition("_")
        order = order or "F"
        ab, mi = MAP[base]
        k = (r["seq"], ab, order, mi, tau if mi == "anchor" else 0)
        if k in seen:                       # real_S1_tau003.jsonl repeats the isolated sweeps
            continue
        seen.add(k)
        alpha, P, ans = list(r["alphas"]), list(r["P"]), list(r["answers"])    # stored ascending
        idx = list(range(len(alpha)))
        if order == "B":
            alpha, P, ans, idx = alpha[::-1], P[::-1], ans[::-1], idx[::-1]
        out.append(dict(model="Qwen/Qwen2.5-VL-3B-Instruct", backend="hf",
                        family="S2lite" if r["continuum"] == "cat_dog" else "S1", seq=r["seq"], continuum=r["continuum"],
                        labels=r["labels"], swapped=r["swapped"], question=None, ablation=ab, order=order, mitigation=mi,
                        tau=tau if mi == "anchor" else 0, s=0.03, lam_max=1.0, px=r["px"], idx=idx, alpha=alpha, P=P,
                        answers=ans, lam=None, truth=None, sec=r["sec"], sim=None, n_tokens_last=None,
                        legacy=dict(file=path, cond=r["cond"], dtype="float16", device="mps")))
dst = os.path.join(ROOT, "results/qwen3b_224_legacy.jsonl")
with open(dst, "w") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
print(len(out), "records ->", dst)
