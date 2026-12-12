import sys, json, collections; sys.path.insert(0, '.')
import numpy as np
from hysteresis_vlm import metrics as M
path = sys.argv[1] if len(sys.argv) > 1 else "results/real_S1.jsonl"
R = collections.defaultdict(dict)
for l in open(path):
    r = json.loads(l); R[r["seq"]][r["cond"]] = np.array(r["P"])[None]
seqs = [s for s in R if "iso" in R[s]]
def valid(s):
    p = R[s]["iso"][0]; return p[0] < 0.1 and p[-1] > 0.9
print("validity filter (P(B)<0.1 at a=0, >0.9 at a=1):", sum(valid(s) for s in seqs), "/", len(seqs), "sequences pass")
use = [s for s in seqs if valid(s)]
out = {"n_valid": len(use), "n_total": len(seqs), "valid": use, "conds": {}}
def H(s, c):
    F, B, I = R[s].get(c + "_F"), R[s].get(c + "_B"), R[s]["iso"]
    if F is None or B is None: return None
    return float(M.width_corr(F, B, I, I)[0])
names = {"full": "A0 full history", "img": "A1 images only", "txt": "A2 answers only", "flip": "A3 flipped answers", "anchor": "AnchorGuard (full history)", "hdd": "HDD always-on (lam=1)"}
for c, nm in names.items():
    hs = [H(s, c) for s in use]; hs = [h for h in hs if h is not None]
    if not hs: continue
    hs = np.array(hs); lo, hi = M.boot_ci(hs) if len(hs) > 1 else (np.nan, np.nan)
    out["conds"][nm] = dict(n=len(hs), H_mean=float(hs.mean()), ci95=[lo, hi], per_seq=hs.round(3).tolist(), p_wilcoxon_gt0=M.wilcoxon_p(hs), p_signflip=M.signflip_p(hs))
if all(n in out["conds"] for n in ["A0 full history", "A1 images only", "A2 answers only"]):
    h = lambda n: out["conds"][n]["H_mean"]
    pv, pt, vms = M.shapley(h("A0 full history"), h("A1 images only"), h("A2 answers only"), 0.0)
    out["shapley"] = dict(phi_vis=pv, phi_txt=pt, VMS=vms)
json.dump(out, open(path.replace(".jsonl", "_eval.json"), "w"), indent=1); print(json.dumps(out, indent=1))
