"""History-Debiased Decoding (report Sec. 5.3, Eq. 5.7).

The history effect b_t is the logit difference that the context alone produces on a
content-free grey probe frame:
    b_t = [z(grey | history) - z(grey | no history)],   z = s_B - s_A
and the debiased logit is  z_t' = z_t - lam_t * b_t.
HDD is the always-on baseline (lam_t = lam_max); AnchorGuard gates lam_t by drift.
"""


def history_effect(backend, question, labels, hist, cache=None):
    """b_t for one frame. `cache` (dict) memoises the no-history grey pass, which does not
    depend on the frame or the history; caching it does not change results because the grey
    pass is deterministic for greedy VLMs and noiseless in the simulator)."""
    a2, b2 = backend.logits_ab(question, labels, hist, backend.grey)
    key = (question, tuple(labels))
    if cache is not None and key in cache:
        a3, b3 = cache[key]
    else:
        a3, b3 = backend.logits_ab(question, labels, [], backend.grey)
        if cache is not None:
            cache[key] = (a3, b3)
    return (b2 - a2) - (b3 - a3)


def debias(z, b, lam):
    return z - lam * b
