"""Report Sec. 6.2 (computed, simulated observer): mitigation benchmark (Table 6.2, Fig. 6.3).
Writes results/sim_mitigation.json."""
import os, sys, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from hysteresis_vlm import sim, metrics as M, plotstyle as PS
PS.apply()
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
STY = {"Full history (baseline)": (PS.GREY, "o", (8, 6)), "No history": (PS.ORANGE, "D", (8, 6)),
       "Answer-free memory": (PS.BLUE, "^", (8, 6)), "HDD, always on (lam=1)": ("#555555", "s", (8, -14)),
       "AnchorGuard + answer-free": (PS.GREEN, "v", (8, -14)), "AnchorGuard (proposed)": (PS.GREEN, "*", (10, -4))}
NICE = {"HDD, always on (lam=1)": "HDD, fixed λ = 1"}
fig = plt.figure(figsize=(7.2, 4.4))
for m, d in t62.items():
    c, mk, off = STY[m]
    plt.errorbar(d["H"][0], d["flips"][0], xerr=d["H"][1], yerr=d["flips"][1], color=c, marker=mk,
                 ms=15 if mk == "*" else 10, capsize=2, ls="none")
    plt.annotate(NICE.get(m, m), (d["H"][0], d["flips"][0]), fontsize=10, xytext=off, textcoords="offset points")
plt.xlabel("Hysteresis width on morph sequences  (lower is better)"); plt.ylabel("Label flips per static sequence\n(lower is better)")
plt.xlim(-0.01, 0.25)
plt.title("Mitigation trade-off, simulated observer (not VLM data)", fontsize=11); plt.tight_layout(); plt.savefig("figures/fig63_tradeoff.png"); plt.close()
print("6.2 done", time.time() - t0, flush=True)

json.dump(out, open("results/sim_mitigation.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float)); print("total", time.time() - t0)
