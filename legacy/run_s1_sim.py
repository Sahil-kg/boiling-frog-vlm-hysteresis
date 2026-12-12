import sys, json, glob, os; sys.path.insert(0, '.')
import numpy as np
from hysteresis_vlm import sim, metrics as M, stimuli
if not os.path.isdir("data/S1"): stimuli.generate_s1("data")
metas = [json.load(open(p)) for p in sorted(glob.glob("data/S1/*/meta.json"))]
print(len(metas), "S1 sequences;", sum(len(glob.glob(f"data/S1/{m['id']}/*.png")) for m in metas), "frames")
n = len(metas); alphas = np.array([m["alphas"] for m in metas])
KV, KT, SIG = 0.3, 1.0, 0.5
cfg = {"A0 full": (KV, KT, False), "A1 images only": (KV, 0, False), "A2 answers only": (0, KT, False),
       "A3 flipped answers": (KV, KT, True), "A4 none": (0, 0, False)}
def H_for(rng, obs, kv, kt, flip):
    PF, _ = sim.sweep(alphas, *obs, SIG, kv, kt, rng, text_flip=flip)
    PB, _ = sim.sweep(alphas[:, ::-1], *obs, SIG, kv, kt, rng, text_flip=flip)
    P0F, _ = sim.sweep(alphas, *obs, SIG, 0, 0, rng, isolated=True); P0B, _ = sim.sweep(alphas, *obs, SIG, 0, 0, rng, isolated=True)
    return M.width_corr(PF, PB[:, ::-1], P0F, P0B)
rng = np.random.default_rng(42); obs = sim.make_observers(n, rng)
res = {k: H_for(rng, obs, *v) for k, v in cfg.items()}
out = {}
for k, h in res.items():
    lo, hi = M.boot_ci(h); out[k] = dict(H=float(h.mean()), ci=[lo, hi], p_wilcoxon=M.wilcoxon_p(h))
pv, pt, vms = M.shapley(*(out[k]["H"] for k in ["A0 full", "A1 images only", "A2 answers only", "A4 none"]))
out["shapley"] = dict(phi_vis=pv, phi_txt=pt, VMS=vms)
# replicate over 300 fresh observer draws for a stable estimate
reps = {k: [] for k in cfg}
for r in range(300):
    g = np.random.default_rng(9000 + r); o = sim.make_observers(n, g)
    for k, v in cfg.items(): reps[k].append(H_for(g, o, *v).mean())
out["replicates_mean_sd"] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in reps.items()}
H = {k: np.mean(v) for k, v in reps.items()}
out["shapley_replicated"] = dict(zip(["phi_vis", "phi_txt", "VMS"], map(float, M.shapley(H["A0 full"], H["A1 images only"], H["A2 answers only"], H["A4 none"]))))
json.dump(out, open("results/s1_sim.json", "w"), indent=1); print(json.dumps(out, indent=1))
