"""AnchorGuard (report Sec. 5.3): drift-from-anchor gate (Eq. 5.6) + embedders.

The gate is shared by the vectorised simulator (sim.py) and the per-frame runner
(protocols.run_sequence), so both use exactly the same formula.

    d_t   = 1 - <e_t, e_anc>                 cosine drift to the anchor frame
    lam_t = lam_max * sigmoid((d_t - tau) / s)
The anchor is the frame at which the model last changed its label (CUSUM-style reference).
"""
import numpy as np

D_EMB = 32


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def gate(drift, tau=0.10, s=0.03, lam_max=1.0):
    """Eq. 5.6. Works on scalars and numpy arrays."""
    return lam_max * sigmoid((drift - tau) / s)


def sim_embed(alpha, emb_noise, rng):
    """Stand-in for CLIP used with the simulated observer: spherical blend of two orthogonal
    class directions plus isotropic noise of norm ~emb_noise. alpha: (n,) array."""
    alpha = np.asarray(alpha, dtype=float)
    n = alpha.shape[0]
    base = np.zeros((n, D_EMB)); th = np.pi / 2 * alpha
    base[:, 0] = np.cos(th); base[:, 1] = np.sin(th)
    e = base + rng.normal(0, emb_noise / np.sqrt(D_EMB), (n, D_EMB))
    return e / np.linalg.norm(e, axis=1, keepdims=True)


class SimEmbedder:
    """Per-frame embedder for SimulatedBackend frames (a frame is its morph level alpha)."""

    def __init__(self, emb_noise=0.02, seed=0):
        self.emb_noise = emb_noise
        self.rng = np.random.default_rng(seed)

    def __call__(self, frame):
        return sim_embed(np.array([float(frame)]), self.emb_noise, self.rng)[0]


class CLIPEmbedder:
    """L2-normalised CLIP ViT-B/32 image embedding (report Table 5.1)."""

    def __init__(self, model_id="openai/clip-vit-base-patch32", device="cpu"):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.m = CLIPModel.from_pretrained(model_id).eval().to(device)
        self.p = CLIPProcessor.from_pretrained(model_id)
        self.device = device

    def __call__(self, im):
        with self.torch.no_grad():
            inp = self.p(images=im.convert("RGB"), return_tensors="pt").to(self.device)
            e = self.m.get_image_features(**inp)
            e = e.pooler_output if hasattr(e, "pooler_output") else e     # transformers >= 5 returns an output object
            e = e[0].float().cpu()
            return (e / e.norm()).numpy()


class AnchorTracker:
    """Anchor bookkeeping for one sweep. Call lam(t, frame) before decoding frame t and
    update(frame, label) after; the anchor resets whenever the predicted label changes."""

    def __init__(self, embedder, tau=0.10, s=0.03, lam_max=1.0):
        self.emb, self.tau, self.s, self.lam_max = embedder, tau, s, lam_max
        self.anc = None; self.last = None; self._e = None

    def lam(self, t, frame):
        self._e = self.emb(frame)
        if self.anc is None:
            self.anc = self._e
        if t == 0:
            return 0.0                          # no history yet, nothing to debias
        d = 1.0 - float(np.dot(self._e, self.anc))
        return float(gate(d, self.tau, self.s, self.lam_max))

    def update(self, frame, label):
        if self.last is not None and label != self.last:
            self.anc = self._e if self._e is not None else self.emb(frame)
        self.last = label
