"""Report Sec. 6.2 (computed, simulated observer): AnchorGuard gate sensitivity to tau and
embedding noise (Table 6.3). Writes results/sim_sensitivity.json."""
import os, sys, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from hysteresis_vlm import sim, metrics as M
os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)
out = {}
t0 = time.time()
KV, KT, SIG = 0.6, 1.2, 1.0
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

json.dump(out, open("results/sim_sensitivity.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float)); print("total", time.time() - t0)
