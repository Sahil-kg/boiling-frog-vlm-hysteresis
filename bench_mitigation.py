"""Report Sec. 6.2 (computed, simulated observer): mitigation benchmark (Table 6.2, Fig. 6.3).
Writes results/sim_mitigation.json."""
import os, sys, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from hysteresis_vlm import sim, metrics as M
os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)
out = {}
t0 = time.time()
# ---------- 6.2 mitigation benchmark ----------
KV, KT, SIG = 0.6, 1.2, 1.0
methods = {  # name: (kv, kt, mitig)
    "Full history (baseline)": (KV, KT, None), "No history": (0, 0, None),
    "Answer-free memory": (KV, 0, None), "HDD, always on (lam=1)": (KV, KT, "hdd"),
    "AnchorGuard + answer-free": (KV, 0, "anchor"), "AnchorGuard (proposed)": (KV, KT, "anchor")}
agg = {m: dict(H=[], D=[], flips=[], acc=[]) for m in methods}
for seed in range(10):
    for m, (kv, kt, mi) in methods.items():
        rng = np.random.default_rng(1000 + seed)                       # common random numbers across methods
        obs = sim.make_observers(60, rng)
        PF, PB, P0F, P0B, _ = sim.run_triplet(60, rng, SIG, kv, kt, mitig=mi, obs=obs)
        agg[m]["H"].append(M.width_corr(PF, PB, P0F, P0B).mean())
        agg[m]["D"].append((M.switch_fwd(PF) - M.logistic_mid(0.5 * (P0F + P0B))).mean())
        rng = np.random.default_rng(2000 + seed); obs = sim.make_observers(60, rng)
        fl, ac = sim.static_scenes(60, rng, SIG, kv, kt, mitig=mi, obs=obs)
        agg[m]["flips"].append(fl.mean()); agg[m]["acc"].append(ac.mean())
t62 = {m: {k: (float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(len(v)))) for k, v in d.items()} for m, d in agg.items()}
out["table62"] = t62
fig = plt.figure(figsize=(6, 4.5))
for m, d in t62.items():
    plt.scatter(d["H"][0], d["flips"][0], s=70); plt.annotate(m, (d["H"][0], d["flips"][0]), fontsize=7, xytext=(4, 4), textcoords="offset points")
plt.xlabel("Hysteresis width on morph sequences (lower better)"); plt.ylabel("Label flips per static sequence (lower better)")
plt.title("Mitigation trade-off, simulated observer (not VLM data)", fontsize=9); plt.tight_layout(); plt.savefig("figures/fig63_tradeoff.png", dpi=150); plt.close()
print("6.2 done", time.time() - t0, flush=True)

json.dump(out, open("results/sim_mitigation.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float)); print("total", time.time() - t0)
