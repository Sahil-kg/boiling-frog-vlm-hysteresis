"""Vectorised simulated observer (Eq. 5.4), HDD, AnchorGuard and sweep protocols.
Noise belongs to the real frame; the grey probe frame is noiseless, so
b_t (Eq. 5.7) equals the history term exactly in the simulator."""
import numpy as np

D_EMB = 32
sigm = lambda x: 1 / (1 + np.exp(-x))

def sim_embed(alpha, emb_noise, rng):
    """Stand-in for CLIP: spherical blend of two orthogonal class directions + noise (norm ~emb_noise)."""
    n = alpha.shape[0]
    base = np.zeros((n, D_EMB)); th = np.pi / 2 * alpha
    base[:, 0] = np.cos(th); base[:, 1] = np.sin(th)
    e = base + rng.normal(0, emb_noise / np.sqrt(D_EMB), (n, D_EMB))
    return e / np.linalg.norm(e, axis=1, keepdims=True)

def sweep(alpha, b, beta, sigma, kv, kt, rng, readout="logprob", R=5, mitig=None,
          tau=0.10, s=0.03, lam_max=1.0, emb_noise=0.02, text_flip=False, isolated=False):
    """alpha: (n,T) in presentation order. Returns (P, labels): P (n,T) = P(B) (logprob) or
    mean sampled answer (sampled); labels (n,R,T) 0/1 greedy-or-sampled answers.
    mitig: None | 'hdd' | 'anchor'."""
    n, T = alpha.shape
    R = 1 if readout == "logprob" else R
    ht = np.zeros((n, R)); P = np.zeros((n, T)); L = np.zeros((n, R, T), dtype=np.int8)
    e_anc = None; last = None
    for t in range(T):
        eps = rng.normal(0, sigma, (n, R))
        base = beta[:, None] * (alpha[:, t:t + 1] - b[:, None]) + eps
        if isolated or t == 0:
            hist = np.zeros((n, R))
        else:
            hv = np.sign(alpha[:, t - 1] - 0.5)[:, None]
            hist = kv * hv + kt * ht * (-1 if text_flip else 1)
        lam = 0.0
        if mitig == "hdd":
            lam = lam_max
        elif mitig == "anchor":
            e_t = sim_embed(alpha[:, t], emb_noise, rng)
            if e_anc is None:
                e_anc = np.repeat(e_t[:, None, :], R, axis=1)
            d = 1 - np.einsum("nd,nrd->nr", e_t, e_anc)
            lam = lam_max * sigm((d - tau) / s)
        z = base + hist - lam * hist
        p = sigm(z)
        lab = (z > 0) if readout == "logprob" else (rng.random((n, R)) < p)
        P[:, t] = p[:, 0] if readout == "logprob" else lab.mean(1)
        L[:, :, t] = lab
        ht = np.where(lab, 1.0, -1.0)
        if mitig == "anchor":
            if last is not None:
                ch = lab != last
                e_anc = np.where(ch[:, :, None], e_t[:, None, :], e_anc)
            last = lab
    return P, L

def make_observers(n, rng, b_sd=0.06, beta_rng=(10, 18)):
    return rng.normal(0.5, b_sd, n), rng.uniform(*beta_rng, n)

def run_triplet(n, rng, sigma, kv, kt, readout="logprob", R=5, mitig=None, text_flip=False,
                obs=None, **kw):
    """Forward, backward and isolated sweeps for n observers. Returns P_F, P_B (ascending alpha), P_0F, P_0B, beta."""
    b, beta = obs if obs is not None else make_observers(n, rng)
    a = np.tile(np.linspace(0, 1, 21), (n, 1))
    PF, _ = sweep(a, b, beta, sigma, kv, kt, rng, readout, R, mitig, text_flip=text_flip, **kw)
    PBr, _ = sweep(a[:, ::-1], b, beta, sigma, kv, kt, rng, readout, R, mitig, text_flip=text_flip, **kw)
    P0F, _ = sweep(a, b, beta, sigma, 0, 0, rng, readout, R, None, isolated=True)
    P0B, _ = sweep(a, b, beta, sigma, 0, 0, rng, readout, R, None, isolated=True)
    return PF, PBr[:, ::-1], P0F, P0B, beta

def static_scenes(n, rng, sigma, kv, kt, readout="logprob", mitig=None, obs=None, **kw):
    """n static noisy scenes, 21 frames each. Returns flips per scene and accuracy."""
    b, beta = obs if obs is not None else make_observers(n, rng)
    sign = rng.choice([-1, 1], n)
    a0 = 0.5 + sign * rng.uniform(0.05, 0.25, n)
    a = np.tile(a0[:, None], (1, 21))
    _, L = sweep(a, b, beta, sigma, kv, kt, rng, readout, 1, mitig, **kw)
    L = L[:, 0, :]
    flips = (L[:, 1:] != L[:, :-1]).sum(1)
    acc = (L == (sign[:, None] > 0)).mean(1)
    return flips, acc
