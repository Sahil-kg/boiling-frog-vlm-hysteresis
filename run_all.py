"""One-command driver for the real-VLM experiments (used by notebooks/kaggle_run_all.ipynb).

Stages (run in this order; each is resumable):
  data       S1 (rendered), S2lite (30 AFHQ cat->dog cross-dissolves), STATIC_S2lite (60 static noisy scenes)
  calibrate  CLIP drift on static scenes vs. morphs -> AnchorGuard tau (results/clip_drift.json)
  core       S2lite: P0, A0-A3, HDD, AnchorGuard (tau 0.10 and calibrated tau), jump control
             STATIC_S2lite: isolated, full history, HDD, AnchorGuard;  S1: same as S2lite, valid sequences only
  eval       evaluate.py over everything in results/ -> results/summary.csv
Each job is split over --gpus processes (one per GPU, CUDA_VISIBLE_DEVICES=i, --shard i/G).
--gpus 0 runs one process that sees every GPU (for 7-8B models spread over two 16 GB cards).

  python run_all.py --stages data,calibrate,core,eval --model Qwen/Qwen2.5-VL-3B-Instruct --tag qwen3b --gpus 2
  python run_all.py --stages data,core,eval --backend sim --tag sim --gpus 0       # CPU dry run of the whole flow
"""
import argparse, glob, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PY = sys.executable
SWEEP = "--protocols P0,P1 --ablations A1,A2,A3 --jump --valid-only"


def sh(cmd, env=None, log=None):
    print("+", cmd, flush=True)
    if log:
        with open(log, "a") as f:
            return subprocess.Popen(cmd, shell=True, cwd=HERE, env=env, stdout=f, stderr=subprocess.STDOUT)
    return subprocess.Popen(cmd, shell=True, cwd=HERE, env=env)


def run_sharded(a, family, extra, name):
    """Run one run_experiment.py job split across GPUs; blocks until all shards finish."""
    G = max(a.gpus, 1); procs = []
    for i in range(G):
        env = dict(os.environ)
        if a.gpus > 0:
            env["CUDA_VISIBLE_DEVICES"] = str(i)
        out = f"results/{a.tag}_{family}_{name}_shard{i}of{G}.jsonl"
        model = "" if a.backend == "sim" else f"--model {a.model} --px {a.px} --dtype {a.dtype}"
        cmd = (f"{PY} run_experiment.py --data {a.data} --family {family} --backend {a.backend} {model} "
               f"--shard {i}/{G} {extra} --out {out}")
        procs.append(sh(cmd, env, log=f"results/logs/{a.tag}_{family}_{name}_shard{i}.log"))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise SystemExit(f"{family}/{name}: shard exit codes {codes}; see results/logs/")


def stage_data(a):
    from hysteresis_vlm import stimuli
    if not stimuli.list_sequences(a.data, "S1"):
        stimuli.generate_s1(a.data)
    if a.backend != "sim" and not stimuli.list_sequences(a.data, "S2lite"):
        stimuli.build_s2_afhq(a.data, n=a.n_s2)
    src = "S2lite" if a.backend != "sim" else "S1"
    if not stimuli.list_sequences(a.data, f"STATIC_{src}"):
        stimuli.make_static(a.data, src, levels=(0.35, 0.65), noise_sd=0.08, jitter=4, seed=0)
    for fam in ("S1", "S2lite", f"STATIC_{src}"):
        print(fam, len(stimuli.list_sequences(a.data, fam)), "sequences", flush=True)


def stage_calibrate(a):
    """tau = 99th percentile of CLIP drift between frames of the same static noisy scene (gate should
    stay shut on noise); chosen without looking at any hysteresis outcome. s = tau / 4."""
    from hysteresis_vlm import stimuli
    from hysteresis_vlm.anchorguard import CLIPEmbedder
    import torch
    emb = CLIPEmbedder(a.clip_model, device="cuda" if torch.cuda.is_available() else "cpu")
    stat, morph = [], {}
    for m in stimuli.list_sequences(a.data, a.static_family):
        fr = stimuli.load_frames(a.data, a.static_family, m["id"]); e0 = emb(fr[0])
        stat += [1 - float(emb(f) @ e0) for f in fr[1:]]
    for fam in ("S2lite", "S1"):
        for m in stimuli.list_sequences(a.data, fam):
            if fam == "S1" and m["continuum"] != "red_blue":
                continue
            fr = stimuli.load_frames(a.data, fam, m["id"]); e0 = emb(fr[0])
            morph.setdefault(fam, []).append([1 - float(emb(f) @ e0) for f in fr])
    tau = float(max(np.percentile(stat, 99), 0.005))
    out = dict(tau=tau, s=tau / 4, static_drift_q50_q95_q99_max=[float(np.percentile(stat, q)) for q in (50, 95, 99, 100)],
               morph_drift_by_alpha={k: np.mean(v, 0).round(4).tolist() for k, v in morph.items()})
    out.update(clip_model=a.clip_model, static_family=a.static_family, n_static_pairs=len(stat))
    json.dump(out, open(a.calib_out, "w"), indent=1)
    print(json.dumps(out, indent=1), flush=True)


def calibrated(a):
    p = os.path.join(HERE, "results/clip_drift.json")
    return json.load(open(p)) if os.path.exists(p) else None


def stage_core(a):
    static = "STATIC_S2lite" if a.backend != "sim" else "STATIC_S1"
    fams = [f for f in a.families.split(",") if f]
    cal = calibrated(a) if a.backend != "sim" else None
    for fam in fams:
        if fam.startswith("STATIC"):
            fam = static
            run_sharded(a, fam, "--static --mitigations hdd,anchor --tau 0.10", "main")
            if cal:
                run_sharded(a, fam, f"--static --mitigations anchor --tau {cal['tau']:.4f} --s {cal['s']:.4f}", "taucal")
        else:
            run_sharded(a, fam, SWEEP + " --mitigations hdd,anchor --tau 0.10", "main")
            if cal:
                run_sharded(a, fam, f"--protocols P0 --mitigations anchor --valid-only --tau {cal['tau']:.4f} --s {cal['s']:.4f}", "taucal")


def stage_eval(a):
    files = sorted(glob.glob(f"results/{a.tag}_*.jsonl"))
    if not files:
        raise SystemExit("nothing to evaluate")
    sh(f"{PY} evaluate.py {' '.join(files)} --out results/summary_{a.tag}.csv").wait()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="data,calibrate,core,eval")
    ap.add_argument("--backend", default="hf"); ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--tag", default="qwen3b"); ap.add_argument("--px", type=int, default=448)
    ap.add_argument("--dtype", default="auto"); ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--data", default="data"); ap.add_argument("--n-s2", type=int, default=30)
    ap.add_argument("--families", default="S2lite,STATIC,S1", help="core-stage families, in priority order")
    ap.add_argument("--static-family", default="STATIC_S2lite", help="static scenes used to calibrate tau")
    ap.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--calib-out", default="results/clip_drift.json")
    a = ap.parse_args()
    os.chdir(HERE); os.makedirs("results/logs", exist_ok=True)
    t0 = time.time()
    for st in a.stages.split(","):
        print(f"===== stage {st} ({(time.time() - t0) / 60:.1f} min elapsed)", flush=True)
        {"data": stage_data, "calibrate": stage_calibrate, "core": stage_core, "eval": stage_eval}[st](a)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)
