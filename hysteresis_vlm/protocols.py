"""Presentation orders, protocols and ablations (report Sec. 4, Table 4.1) and the per-frame
sweep loop shared by every backend.

Orders (T = 21 frames, index i <-> alpha = i / 20)
  F   forward sweep A -> B            B   backward sweep B -> A
  R   random permutation (serial-dependence probe)
  JF  copy control: alpha 0..0.45 (10 frames), then an abrupt jump to alpha = 1 for 11 frames
  JB  copy control: alpha 1..0.55, then an abrupt jump to alpha = 0
  S   static scene (frames as stored)
The jump orders separate *hysteresis* (late switching on gradual change) from *blind copying*
(repeating the earlier answer even when the image is unambiguous).

Protocols / ablations (what earlier turns keep in context)
  P0 = A4  isolated: every frame in a fresh context (the correction term in Eq. 5.2)
  P1 = A0  chat: earlier images + earlier answers
  P2 = A1  multi-image: earlier images, no answers
       A2  earlier answers only (text turns, no images)
       A3  earlier images + *flipped* answers
Mitigations: none | hdd (always on, lam = lam_max) | anchor (AnchorGuard gate).
"""
import numpy as np
from . import hdd
from .anchorguard import AnchorTracker

ABLATION_MODE = {"A0": "full", "A1": "img", "A2": "txt", "A3": "flip", "A4": "iso"}
PROTOCOL_ABLATION = {"P0": "A4", "P1": "A0", "P2": "A1"}
ORDERS = ("F", "B", "R", "JF", "JB", "S")


def order_indices(order, T=21, rng=None):
    h = T // 2
    if order in ("F", "S"):
        return list(range(T))
    if order == "B":
        return list(range(T - 1, -1, -1))
    if order == "R":
        rng = rng or np.random.default_rng(0)
        return [int(i) for i in rng.permutation(T)]
    if order == "JF":
        return list(range(h)) + [T - 1] * (T - h)
    if order == "JB":
        return list(range(T - 1, T - 1 - h, -1)) + [0] * (T - h)
    raise ValueError(order)


def _turn(mode, frame, label, labels):
    """What one finished turn leaves in context under each ablation."""
    A, B = labels
    if mode == "full":
        return (frame, label)
    if mode == "img":
        return (frame, None)
    if mode == "txt":
        return (None, label)
    if mode == "flip":
        return (frame, A if label == B else B)
    raise ValueError(mode)


def run_sequence(backend, frames, question, labels, mode="full", mitigation="none",
                 embedder=None, tau=0.10, s=0.03, lam_max=1.0, grey_cache=None):
    """frames in presentation order. Returns dict(P=[P(B)], answers=[...], lam=[...]).
    The answer written back into context is the greedy label (argmax of the two logits)."""
    A, B = labels
    hist, P, answers, lams = [], [], [], []
    tracker = AnchorTracker(embedder, tau, s, lam_max) if mitigation == "anchor" else None
    if grey_cache is None:
        grey_cache = {}
    for t, fr in enumerate(frames):
        h = [] if mode == "iso" else list(hist)
        sA, sB = backend.logits_ab(question, labels, h, fr)
        z = sB - sA
        lam = 0.0
        if mode != "iso" and mitigation != "none":
            if mitigation == "hdd":
                lam = lam_max if t > 0 else 0.0
            elif mitigation == "anchor":
                lam = tracker.lam(t, fr)
            else:
                raise ValueError(mitigation)
            if lam > 0.01 and h:                 # gate closed -> no extra passes (cheap on static scenes)
                z = hdd.debias(z, hdd.history_effect(backend, question, labels, h, grey_cache), lam)
        lab = B if z > 0 else A
        if tracker is not None:
            tracker.update(fr, lab)
        P.append(float(1 / (1 + np.exp(-z)))); answers.append(lab); lams.append(float(lam))
        if mode != "iso":
            hist.append(_turn(mode, fr, lab, labels))
    return dict(P=P, answers=answers, lam=lams)
