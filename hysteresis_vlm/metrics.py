import numpy as np
from scipy import stats, optimize
ALPHA = np.linspace(0, 1, 21)

def _cross(P, pos, cond, none_val):
    """First index (in sweep order) where cond(P) holds; linear interpolation of the 0.5 crossing."""
    n = len(P); m = cond(P); i = m.argmax(1); j = np.maximum(i - 1, 0); r = np.arange(n)
    p0, p1 = P[r, j], P[r, i]
    frac = np.clip((0.5 - p0) / np.where(p1 != p0, p1 - p0, 1e-12), 0, 1)
    x = np.where(i == 0, pos[0], pos[j] + frac * (pos[i] - pos[j]))
    return np.where(m.any(1), x, none_val)

def switch_fwd(P, a=ALPHA):
    """P in ascending-alpha order (forward sweep): alpha where P(B) first exceeds 0.5."""
    return _cross(P, a, lambda p: p > 0.5, 1.0)

def switch_bwd(P, a=ALPHA):
    """P stored in ascending-alpha order (backward sweep): alpha where P(B) first drops below 0.5 from alpha=1."""
    return _cross(P[:, ::-1], a[::-1], lambda p: p < 0.5, 0.0)

def width_raw(PF, PB):
    return switch_fwd(PF) - switch_bwd(PB)

def width_corr(PF, PB, P0F, P0B):
    return width_raw(PF, PB) - width_raw(P0F, P0B)

def logistic_mid(P, a=ALPHA):
    """Per-row midpoint of a fitted logistic (psychometric function, Eq. 5.3)."""
    out = np.empty(len(P)); f = lambda x, m, k: 1 / (1 + np.exp(-k * (x - m)))
    for r, y in enumerate(P):
        try:
            popt, _ = optimize.curve_fit(f, a, y, p0=[0.5, 12], maxfev=2000); out[r] = popt[0]
        except Exception:
            out[r] = switch_fwd(y[None])[0]
    return out

def boot_ci(x, B=2000, seed=0):
    rng = np.random.default_rng(seed); x = np.asarray(x)
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def wilcoxon_p(x):
    x = np.asarray(x)
    if np.allclose(x, 0): return 1.0
    return float(stats.wilcoxon(x, alternative="greater").pvalue)

def signflip_p(x, B=5000, seed=0):
    rng = np.random.default_rng(seed); x = np.asarray(x); obs = x.mean()
    s = (rng.choice([-1, 1], (B, len(x))) * x).mean(1)
    return float((1 + (s >= obs).sum()) / (B + 1))

def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1, run)
    return adj

def shapley(H0, H1, H2, H4):
    pv = 0.5 * ((H1 - H4) + (H0 - H2)); pt = 0.5 * ((H2 - H4) + (H0 - H1))
    return pv, pt, pv / (pv + pt) if (pv + pt) != 0 else float("nan")
