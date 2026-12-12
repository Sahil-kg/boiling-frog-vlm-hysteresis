"""Sweep loop (report Sec. 7): runs protocols / ablations / mitigations on a frame-store family and
appends one JSON line per sweep to --out. Resumable (finished sweeps are skipped) and shardable.

Examples
  python run_experiment.py --family S1 --backend sim --protocols P0,P1,P2 --ablations A0,A1,A2,A3 \
      --out results/sim_S1.jsonl
  python run_experiment.py --family S2 --backend hf --model Qwen/Qwen2.5-VL-3B-Instruct \
      --protocols P0,P1 --ablations A0,A1,A2,A3 --mitigations hdd,anchor --valid-only --out results/qwen3b_S2.jsonl
  python run_experiment.py --family STATIC_S2 --backend hf --model ... --static --mitigations hdd,anchor
"""
import argparse, json, os, sys, time, zlib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hysteresis_vlm import stimuli
from hysteresis_vlm.protocols import ABLATION_MODE, PROTOCOL_ABLATION, order_indices, run_sequence

# One-word answers per continuum: (word for class A, word for class B, phrase, noun).
# The two words never share a first token; their order in the question alternates by sequence.
WORDS = {"circle_square": ("circle", "square", None, "figure"),
         "wide_tall": ("wide", "tall", None, "oval"),
         "left_right": ("left", "right", None, "bar"),
         "red_blue": ("red", "blue", None, "disc"),
         "cat_dog": ("cat", "dog", None, "animal")}


def words_for(meta):
    if "words" in meta:                               # S3/S4 metas carry their own words + noun
        w = meta["words"]; return w[0], w[1], meta.get("noun", "image")
    A, B, _, noun = WORDS[meta["continuum"]]
    return A, B, noun


def question(meta, swap):
    A, B, noun = words_for(meta)
    x, y = (B, A) if swap else (A, B)
    if meta.get("question"):
        return meta["question"].format(x=x, y=y)
    if meta["continuum"] == "left_right":
        return f"Is the {noun} in the image tilted to the {x} or to the {y}? Reply in one word: '{x}' or '{y}'."
    return f"Is the {noun} in the image {x} or {y}? Reply in one word: '{x}' or '{y}'."


def conditions(a):
    """List of (ablation, order, mitigation) sweeps to run for one sequence."""
    out = []
    if a.static:
        out += [("A4", "S", "none"), ("A0", "S", "none")]
        out += [(ab, "S", "none") for ab in a.ablations if ab not in ("A0", "A4")]
        out += [("A0", "S", mi) for mi in a.mitigations]
        return out
    abl = []
    for p in a.protocols:
        abl.append(PROTOCOL_ABLATION[p])
    abl += [x for x in a.ablations if x not in abl]
    for ab in abl:
        if ab == "A4":
            out += [("A4", o, "none") for o in (["F"] if a.iso_once else ["F", "B"])]
        else:
            out += [(ab, o, "none") for o in a.orders]
    for mi in a.mitigations:
        out += [("A0", o, mi) for o in a.orders]
    if a.jump:
        out += [("A0", "JF", "none"), ("A0", "JB", "none")]
    if a.random_order:
        out += [("A0", "R", "none")]
    seen = set(); return [c for c in out if not (c in seen or seen.add(c))]


def key(r):
    return (r["model"], r["seq"], r["ablation"], r["order"], r["mitigation"], round(r.get("tau", 0), 4), r.get("px"))


def is_valid(iso_P_asc):
    return iso_P_asc[0] < 0.1 and iso_P_asc[-1] > 0.9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--family", default="S1")
    ap.add_argument("--backend", default="sim", choices=["sim", "hf", "qwen", "internvl", "llava"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--px", type=int, default=448); ap.add_argument("--dtype", default="auto")
    ap.add_argument("--seqs", default="all"); ap.add_argument("--shard", default="0/1")
    ap.add_argument("--protocols", default="P0,P1"); ap.add_argument("--ablations", default="")
    ap.add_argument("--orders", default="F,B"); ap.add_argument("--mitigations", default="")
    ap.add_argument("--tau", type=float, default=0.10); ap.add_argument("--s", type=float, default=0.03)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--static", action="store_true", help="family holds static noisy scenes")
    ap.add_argument("--jump", action="store_true", help="add the JF/JB copy-control sweeps")
    ap.add_argument("--random-order", action="store_true", help="add one random-order sweep (serial dependence)")
    ap.add_argument("--valid-only", action="store_true", help="skip sequences failing the isolated-frame validity filter")
    ap.add_argument("--maxsec", type=float, default=1e12)
    ap.add_argument("--kv", type=float, default=0.3); ap.add_argument("--kt", type=float, default=1.0)
    ap.add_argument("--sigma", type=float, default=0.5); ap.add_argument("--emb-noise", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.protocols = [x for x in a.protocols.split(",") if x]; a.ablations = [x for x in a.ablations.split(",") if x]
    a.orders = [x for x in a.orders.split(",") if x]; a.mitigations = [x for x in a.mitigations.split(",") if x and x != "none"]

    metas = stimuli.list_sequences(a.data, a.family)
    if not metas:
        sys.exit(f"no sequences in {a.data}/{a.family}")
    if a.seqs != "all":
        want = set(a.seqs.split(",")); metas = [m for m in metas if m["id"] in want]
    k, n = map(int, a.shard.split("/")); metas = metas[k::n]

    sim = a.backend == "sim"
    if sim:
        from hysteresis_vlm.backends import SimulatedBackend
        from hysteresis_vlm.anchorguard import SimEmbedder
        backend = SimulatedBackend(kv=a.kv, kt=a.kt, sigma=a.sigma, seed=a.seed)
        embedder = SimEmbedder(a.emb_noise, seed=a.seed + 1) if "anchor" in a.mitigations else None
        model_name = backend.name; obs_rng = np.random.default_rng(a.seed + 2)
    else:
        from hysteresis_vlm.backends import HFChatVLM
        backend = HFChatVLM(a.model, px=a.px, dtype=a.dtype)
        embedder = None
        if "anchor" in a.mitigations:
            from hysteresis_vlm.anchorguard import CLIPEmbedder
            embedder = CLIPEmbedder(a.clip_model, device="cuda" if backend.device == "cuda" else "cpu")
        model_name = a.model
    a.iso_once = getattr(backend, "deterministic", False)
    conds = conditions(a)

    done, iso = set(), {}
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line); done.add(key(r))
            if r["ablation"] == "A4" and r["order"] == "F" and r["model"] == model_name:
                iso[r["seq"]] = r["P"]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    grey_cache = {}; t_start = time.time()
    print(f"{len(metas)} sequences x {len(conds)} sweeps: {conds}", flush=True)
    for m in metas:
        sid = m["id"]; T = len(m["alphas"]); alphas = np.array(m["alphas"], dtype=float)
        if sim:
            backend.b, backend.beta = backend.draw_observer(obs_rng)     # one observer per sequence
            frames_all = list(alphas)
        else:
            frames_all = stimuli.load_frames(a.data, a.family, sid, T)
        src = m.get("source_seq", sid)               # static scenes inherit the word order of their source
        swap = int(src.split("_")[-1]) % 2 == 1
        q = question(m, swap); A, B, _ = words_for(m)
        for ab, order, mi in conds:
            rec_key = (model_name, sid, ab, order, mi, round(a.tau if mi == "anchor" else 0, 4), None if sim else a.px)
            if rec_key in done:
                continue
            if a.valid_only and ab != "A4" and not m.get("static"):
                if sid not in iso:
                    print(f"{sid}: no isolated sweep yet, skipping {ab}/{order}/{mi}", flush=True); continue
                if not is_valid(iso[sid]):
                    continue
            if time.time() - t_start > a.maxsec:
                print("time budget reached", flush=True); return
            t0 = time.time()
            idx = order_indices(order, T, np.random.default_rng(zlib.crc32(sid.encode())))
            res = run_sequence(backend, [frames_all[i] for i in idx], q, (A, B), ABLATION_MODE[ab], mi,
                               embedder, a.tau, a.s, a.lam, grey_cache)
            rec = dict(model=model_name, backend=a.backend, family=a.family, seq=sid, continuum=m["continuum"],
                       labels=[A, B], swapped=swap, question=q, ablation=ab, order=order, mitigation=mi,
                       tau=a.tau if mi == "anchor" else 0, s=a.s, lam_max=a.lam, px=None if sim else a.px,
                       idx=idx, alpha=[float(alphas[i]) for i in idx], P=res["P"], answers=res["answers"],
                       lam=res["lam"], truth=(A, B)[m["truth_side"]] if m.get("static") else None, sec=time.time() - t0,
                       sim=dict(kv=a.kv, kt=a.kt, sigma=a.sigma, b=backend.b, beta=backend.beta) if sim else None,
                       n_tokens_last=getattr(backend, "n_tokens_last", None))
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            done.add(rec_key)
            if ab == "A4" and order == "F":
                iso[sid] = res["P"]
            print(f"{sid} {ab}/{order}/{mi} {rec['sec']:.1f}s P=" + " ".join(f"{p:.2f}" for p in res["P"]), flush=True)


if __name__ == "__main__":
    main()
