"""Aggregate run_experiment.py output (report Sec. 7.3) into summary.csv / summary.json.

Per (model, family, px) group:
  sweeps  : corrected width H (Eq. 5.2) per ablation x mitigation, bootstrap 95% CI, one-sided
            Wilcoxon and sign-flip p (H > 0), Holm-adjusted p, lag D (Eq. 5.3), switch points,
            gate-open rate, Shapley split / VMS (Eq. 5.5) when A0, A1, A2 are present
  static  : label flips per scene and accuracy vs. the true side (static noisy scenes)
  jump    : copy control -- share of unambiguous post-jump frames labelled correctly
  serial  : random order -- shift of the logit toward the previous answer (serial dependence)
Sequences failing the isolated-frame validity filter (P(B) < 0.1 at alpha 0, > 0.9 at alpha 1)
are dropped from sweep statistics (use --no-filter to keep them).

  python evaluate.py results/qwen3b_S2.jsonl [more.jsonl ...] --out results/summary.csv
"""
import argparse, collections, csv, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hysteresis_vlm import metrics as M

NAMES = {"A0": "A0 full history", "A1": "A1 images only", "A2": "A2 answers only",
         "A3": "A3 flipped answers", "A4": "A4 isolated"}


def load(paths):
    recs = []
    for p in paths:
        for line in open(p):
            if line.strip():
                recs.append(json.loads(line))
    return recs


def asc(r):
    """P in ascending-alpha order (for F/B/A4 sweeps)."""
    o = np.argsort(r["alpha"], kind="stable")
    return np.asarray(r["P"])[o]


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def mlabel(r):
    if r["mitigation"] == "none":
        return "none"
    return r["mitigation"] + (f"(tau={r['tau']:g})" if r["mitigation"] == "anchor" else "")


def stats_row(h):
    h = np.asarray(h, float)
    lo, hi = M.boot_ci(h) if len(h) > 1 else (float("nan"), float("nan"))
    return dict(n=len(h), H_mean=float(h.mean()), ci_lo=lo, ci_hi=hi,
                p_wilcoxon=M.wilcoxon_p(h) if len(h) > 1 else float("nan"),
                p_signflip=M.signflip_p(h) if len(h) > 1 else float("nan"))


def eval_group(recs, use_filter=True):
    by = collections.defaultdict(dict)                 # seq -> (ablation, order, mlabel) -> record
    for r in recs:
        by[r["seq"]][(r["ablation"], r["order"], mlabel(r))] = r
    static = any(r.get("truth") for r in recs)
    rows, detail = [], {}

    if static:
        cell = collections.defaultdict(lambda: dict(flips=[], acc=[], gate=[]))
        for sid, d in by.items():
            for (ab, order, ml), r in d.items():
                ans = r["answers"]; c = cell[(ab, ml)]
                c["flips"].append(sum(a != b for a, b in zip(ans[1:], ans[:-1])))
                c["acc"].append(float(np.mean([a == r["truth"] for a in ans])))
                if r["mitigation"] != "none" and r.get("lam") is not None:
                    c["gate"].append(float(np.mean(np.asarray(r["lam"][1:]) > 0.5)))
        for (ab, ml), c in sorted(cell.items()):
            f = np.asarray(c["flips"], float)
            rows.append(dict(kind="static", ablation=NAMES.get(ab, ab), mitigation=ml, n=len(f),
                             flips_mean=float(f.mean()), flips_se=float(f.std(ddof=1) / np.sqrt(len(f))) if len(f) > 1 else float("nan"),
                             acc_mean=float(np.mean(c["acc"])), gate_open=float(np.mean(c["gate"])) if c["gate"] else float("nan")))
        return rows, detail

    iso = {}
    for sid, d in by.items():
        if ("A4", "F", "none") in d:
            iF = asc(d[("A4", "F", "none")]); iB = asc(d[("A4", "B", "none")]) if ("A4", "B", "none") in d else iF
            iso[sid] = (iF, iB)
    valid = [s for s in iso if (not use_filter) or (iso[s][0][0] < 0.1 and iso[s][0][-1] > 0.9)]
    detail["n_with_isolated"] = len(iso); detail["valid"] = sorted(valid)
    rows.append(dict(kind="validity", n=len(valid), note=(f"{len(valid)}/{len(iso)} sequences pass the validity filter" if use_filter
                                                    else f"validity filter off ({len(iso)} sequences)")))

    conds = sorted({(ab, ml) for s in valid for (ab, o, ml) in by[s] if o == "F" and ab != "A4"})
    Hmean = {}
    for ab, ml in conds:
        hs, D, aF, aB, gate, never, sids = [], [], [], [], [], 0, []
        for s in valid:
            d = by[s]
            if (ab, "F", ml) not in d or (ab, "B", ml) not in d:
                continue
            F, B = asc(d[(ab, "F", ml)])[None], asc(d[(ab, "B", ml)])[None]
            iF, iB = iso[s][0][None], iso[s][1][None]
            hs.append(float(M.width_corr(F, B, iF, iB)[0])); sids.append(s)
            aF.append(float(M.switch_fwd(F)[0])); aB.append(float(M.switch_bwd(B)[0]))
            never += int(not (F[0] > 0.5).any())
            D.append(float(M.switch_fwd(F)[0] - M.logistic_mid(0.5 * (iF + iB))[0]))
            if ml != "none" and d[(ab, "F", ml)].get("lam") is not None:
                gate.append(float(np.mean(np.r_[d[(ab, "F", ml)]["lam"][1:], d[(ab, "B", ml)]["lam"][1:]] > 0.5)))
        if not hs:
            continue
        row = dict(kind="sweep", ablation=NAMES.get(ab, ab), mitigation=ml, **stats_row(hs),
                   D_mean=float(np.mean(D)), alphaF_mean=float(np.mean(aF)), alphaB_mean=float(np.mean(aB)),
                   n_never_switch_F=never, gate_open=float(np.mean(gate)) if gate else float("nan"))
        rows.append(row); Hmean[(ab, ml)] = row["H_mean"]
        detail[f"{ab}|{ml}"] = dict(seqs=sids, H=hs, alphaF=aF, alphaB=aB)
    sw = [r for r in rows if r["kind"] == "sweep"]
    fin = [r for r in sw if np.isfinite(r["p_wilcoxon"])]
    if fin:
        for r, p in zip(fin, M.holm([r["p_wilcoxon"] for r in fin])):
            r["p_holm"] = float(p)
    if all((x, "none") in Hmean for x in ("A0", "A1", "A2")):
        pv, pt, vms = M.shapley(Hmean[("A0", "none")], Hmean[("A1", "none")], Hmean[("A2", "none")], 0.0)
        rows.append(dict(kind="shapley", phi_vis=float(pv), phi_txt=float(pt), VMS=float(vms),
                         note="H(A4)=0 by construction of the corrected width"))

    # copy control: after an abrupt jump to an unambiguous end frame, is the new class reported?
    for order, want in (("JF", 1), ("JB", 0)):
        rate, first = [], []
        for s in valid:
            r = by[s].get(("A0", order, "none"))
            if r is None:
                continue
            h = len(r["P"]) // 2; post = np.asarray(r["P"][h:])
            ok = post > 0.5 if want == 1 else post < 0.5
            rate.append(float(ok.mean())); first.append(float(ok[0]))
        if rate:
            iso_ok = float(np.mean([(iso[s][0][-1] > 0.5) if want == 1 else (iso[s][0][0] < 0.5) for s in valid]))
            rows.append(dict(kind="jump", ablation="A0 full history", order=order, n=len(rate),
                             correct_after_jump=float(np.mean(rate)), correct_first_jump_frame=float(np.mean(first)),
                             isolated_correct=iso_ok))

    # serial dependence on random order: logit shift toward the previous answer vs. isolated
    shifts = []
    for s in valid:
        r = by[s].get(("A0", "R", "none"))
        if r is None:
            continue
        iz = logit(iso[s][0]); z = logit(r["P"]); idx = r["idx"]; A, B = r["labels"]
        for t in range(1, len(idx)):
            shifts.append((1 if r["answers"][t - 1] == B else -1) * (z[t] - iz[idx[t]]))
    if shifts:
        sh = np.asarray(shifts)
        lo, hi = M.boot_ci(sh)
        rows.append(dict(kind="serial", ablation="A0 full history", order="R", n=len(sh),
                         shift_toward_prev_logit=float(sh.mean()), ci_lo=lo, ci_hi=hi))
    return rows, detail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+"); ap.add_argument("--out", default="results/summary.csv")
    ap.add_argument("--no-filter", action="store_true")
    a = ap.parse_args()
    recs = load(a.paths)
    groups = collections.defaultdict(list)
    for r in recs:
        groups[(r["model"], r["family"], r.get("px"))].append(r)
    allrows, alldetail = [], {}
    for (model, fam, px), rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        rows, det = eval_group(rs, not a.no_filter)
        for r in rows:
            allrows.append(dict(model=model, family=fam, px=px, **r))
        alldetail[f"{model}|{fam}|{px}"] = det
    cols = []
    for r in allrows:
        cols += [k for k in r if k not in cols]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in allrows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    json.dump(dict(rows=allrows, detail=alldetail), open(a.out.replace(".csv", ".json"), "w"), indent=1, default=float)
    for r in allrows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if v is not None})


if __name__ == "__main__":
    main()
