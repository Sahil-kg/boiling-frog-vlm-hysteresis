"""Report Sec. 6.1 (computed, simulated observer): estimator bias/recovery (Table 6.1, Fig. 6.1)
and detection power of the one-sided Wilcoxon test (Fig. 6.2). Writes results/sim_estimator.json."""
import os, sys, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from hysteresis_vlm import sim, metrics as M, plotstyle as PS
PS.apply()
os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)
out = {}
t0 = time.time()
# ---------- 6.1a estimator bias / recovery ----------
settings = {"Log-prob, s=0.5": ("logprob", 0.5), "Log-prob, s=1.5": ("logprob", 1.5), "Sampled, R=5": ("sampled", 1.0)}
kts = np.linspace(-1.5, 1.5, 16); STUD, N = 150, 30
rec = {}
for name, (ro, sg) in settings.items():
    rows = []
    for k in kts:
        rng = np.random.default_rng(int(k * 100) + 1007)
        PF, PB, P0F, P0B, beta = sim.run_triplet(STUD * N, rng, sg, 0, k, readout=ro)
        true = (2 * k / beta).reshape(STUD, N).mean(1)
        raw = M.width_raw(PF, PB).reshape(STUD, N).mean(1); cor = M.width_corr(PF, PB, P0F, P0B).reshape(STUD, N).mean(1)
        rows.append(dict(kt=k, true=true.mean(), raw=raw.mean(), cor=cor.mean(),
                         raw_lo=np.percentile(raw, 2.5), raw_hi=np.percentile(raw, 97.5),
                         cor_lo=np.percentile(cor, 2.5), cor_hi=np.percentile(cor, 97.5)))
    rec[name] = rows
bias = {}
for name, rows in rec.items():
    r0 = min(rows, key=lambda r: abs(r["kt"]))  # kt closest to 0 (kt=-0.1)
    bias[name] = dict(raw_bias_at_H0=float(np.mean([r["raw"] - r["true"] for r in rows if abs(r["kt"]) < 0.25])),
                      raw_maxerr=float(max(abs(r["raw"] - r["true"]) for r in rows)),
                      cor_bias=float(np.mean([r["cor"] - r["true"] for r in rows])),
                      cor_maxerr=float(max(abs(r["cor"] - r["true"]) for r in rows)))
out["table61"] = bias
STY = {"Log-prob, s=0.5": (PS.BLUE, "o", "Log-prob readout, low image noise (σ=0.5)"),
       "Log-prob, s=1.5": (PS.GREEN, "^", "Log-prob readout, high image noise (σ=1.5)"),
       "Sampled, R=5": (PS.ORANGE, "s", "Sampled answers, 5 runs per sweep (σ=1)")}
fig, ax = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
for name, rows in rec.items():
    c, mk, lab = STY[name]; x = [r["true"] for r in rows]
    for a_, key in zip(ax, ["raw", "cor"]):
        a_.errorbar(x, [r[key] for r in rows], yerr=[[r[key] - r[key + "_lo"] for r in rows], [r[key + "_hi"] - r[key] for r in rows]],
                    color=c, marker=mk, capsize=2, label=lab)
for a_, t in zip(ax, ["(a) First-switch rule", "(b) Isolated-frame correction"]):
    a_.plot([-.3, .3], [-.3, .3], ":", color="#bbbbbb", lw=1.2); a_.set_title(t); a_.set_xlabel("True mean width 2κ/β")
ax[0].set_ylabel("Estimated mean H (N = 30)")
fig.suptitle("Recovery of a known hysteresis width (simulated observers, 150 studies per point)", y=1.0)
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=1, bbox_to_anchor=(0.5, -0.17))
plt.tight_layout(); plt.savefig("figures/fig61_recovery.png"); plt.close()
print("6.1a done", time.time() - t0, flush=True)

# ---------- 6.1b power ----------
Ns = [5, 10, 15, 20, 30, 45, 60]; TR = 300; power = {}
for k in [0.0, 0.25, 0.5, 1.0]:
    rng = np.random.default_rng(int(k * 1000) + 3)
    PF, PB, P0F, P0B, _ = sim.run_triplet(TR * 60, rng, 1.0, 0, k, readout="sampled")
    Hc = M.width_corr(PF, PB, P0F, P0B).reshape(TR, 60)
    power[k] = {n: float(np.mean([M.wilcoxon_p(Hc[t, :n]) < 0.05 for t in range(TR)])) for n in Ns}
    if k == 0.0:
        power["perm_null_N30"] = float(np.mean([M.signflip_p(Hc[t, :30], B=500, seed=t) < 0.05 for t in range(TR)]))
out["power"] = {str(k): v for k, v in power.items()}
fig = plt.figure(figsize=(7, 4.2)); Einv = np.log(18 / 10) / 8          # E[1/beta], beta ~ U(10, 18)
for k, c, mk in [(0.25, PS.BLUE, "o"), (0.5, PS.ORANGE, "s"), (1.0, PS.GREEN, "^")]:
    plt.plot(Ns, [power[k][n] for n in Ns], color=c, marker=mk, label=f"κ = {k}  (mean width ≈ {2 * k * Einv:.3f})")
plt.axhline(0.8, ls="--", c="gray", lw=1.2); plt.text(35, 0.82, "80% power", color="#666666", fontsize=10)
plt.xlabel("Number of morph sequences N"); plt.ylabel("P(detect H > 0), Wilcoxon, α = 0.05"); plt.ylim(0, 1.04)
plt.title("Power, sampled answers, σ = 1, corrected estimator (simulated)", fontsize=11)
plt.legend(loc="lower right", fontsize=9.5); plt.tight_layout(); plt.savefig("figures/fig62_power.png"); plt.close()
print("6.1b done", time.time() - t0, flush=True)

json.dump(out, open("results/sim_estimator.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float)); print("total", time.time() - t0)
