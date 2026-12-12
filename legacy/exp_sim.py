import sys, json, time; sys.path.insert(0, '.')
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from hysteresis_vlm import sim, metrics as M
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
fig, ax = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
for name, rows in rec.items():
    x = [r["true"] for r in rows]
    ax[0].errorbar(x, [r["raw"] for r in rows], yerr=[[r["raw"] - r["raw_lo"] for r in rows], [r["raw_hi"] - r["raw"] for r in rows]], marker="o", ms=3, capsize=2, label=name)
    ax[1].errorbar(x, [r["cor"] for r in rows], yerr=[[r["cor"] - r["cor_lo"] for r in rows], [r["cor_hi"] - r["cor"] for r in rows]], marker="o", ms=3, capsize=2, label=name)
for a_, t in zip(ax, ["(a) First-switch rule", "(b) Isolated-frame correction"]):
    a_.plot([-.22, .22], [-.22, .22], "k:", lw=1); a_.set_title(t); a_.set_xlabel("True mean width 2κ/β")
ax[0].set_ylabel("Estimated mean H (N=30)"); ax[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig("figures/fig61_recovery.png", dpi=150); plt.close()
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
fig = plt.figure(figsize=(6, 4))
for k in [0.25, 0.5, 1.0]:
    plt.plot(Ns, [power[k][n] for n in Ns], marker="o", label=f"κ={k}")
plt.axhline(0.8, ls="--", c="gray"); plt.xlabel("Number of morph sequences N"); plt.ylabel("P(detect H>0), Wilcoxon α=0.05")
plt.legend(); plt.tight_layout(); plt.savefig("figures/fig62_power.png", dpi=150); plt.close()
print("6.1b done", time.time() - t0, flush=True)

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

# ---------- 6.3 gate sensitivity ----------
t63 = {}
for en in [0.02, 0.05, 0.10]:
    for tau in [0.05, 0.10, 0.20]:
        Hs, Fs = [], []
        for seed in range(5):
            rng = np.random.default_rng(3000 + seed); obs = sim.make_observers(40, rng)
            PF, PB, P0F, P0B, _ = sim.run_triplet(40, rng, SIG, KV, KT, mitig="anchor", obs=obs, tau=tau, emb_noise=en)
            Hs.append(M.width_corr(PF, PB, P0F, P0B).mean())
            rng = np.random.default_rng(4000 + seed); obs = sim.make_observers(40, rng)
            Fs.append(sim.static_scenes(40, rng, SIG, KV, KT, mitig="anchor", obs=obs, tau=tau, emb_noise=en)[0].mean())
        t63[f"{en}|{tau}"] = (float(np.mean(Hs)), float(np.mean(Fs)))
out["table63"] = t63

json.dump(out, open("results/sim_results.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float)); print("total", time.time() - t0)
