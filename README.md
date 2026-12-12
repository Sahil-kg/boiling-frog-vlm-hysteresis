# The Boiling-Frog Problem: perceptual hysteresis in vision-language models

Toolkit for the DTU Minor Project report *"The Boiling-Frog Problem: Measuring and Reducing Perceptual
Hysteresis in Vision-Language Models"*. It shows a VLM a slow morph (class A -> B and back), keeps the
earlier frames and/or answers in the chat context, and measures how far the switch point moves with
history (corrected hysteresis width H, Eq. 5.2). It also implements two training-free fixes:
HDD (always-on history debiasing) and **AnchorGuard** (debiasing gated by CLIP drift since the last label change).

What has actually been run, and what has not, is in [RESULTS.md](RESULTS.md).

## Layout

| File | Role (report Table 7.1) |
|---|---|
| `hysteresis_vlm/stimuli.py` | S1 renderer, S2lite (AFHQ cat->dog) builder, static noisy scenes, DiffMorpher indexer, S4 img2img sweep, loader |
| `hysteresis_vlm/protocols.py` | Orders F/B/R + jump control JF/JB, protocols P0-P2, ablations A0-A4, per-frame sweep loop |
| `hysteresis_vlm/backends.py` | `logits_ab` interface: `SimulatedBackend` (CPU, Eq. 5.4), `HFChatVLM` (Qwen2.5-VL, InternVL3-hf, LLaVA-OV-hf) |
| `hysteresis_vlm/hdd.py` | Grey-probe history effect and debiasing (Eq. 5.7) |
| `hysteresis_vlm/anchorguard.py` | Drift gate (Eq. 5.6), anchor tracking, `CLIPEmbedder`, `SimEmbedder` |
| `hysteresis_vlm/metrics.py` | Switch points, corrected H, logistic midpoint, bootstrap, Wilcoxon, sign-flip, Holm, Shapley |
| `hysteresis_vlm/sim.py` | Vectorised simulated observer for the large simulation studies |
| `run_experiment.py` | Sweep loop for any backend; writes one JSON line per sweep (resumable, shardable) |
| `evaluate.py` | Validity filter, H with CI/p-values, lag D, Shapley/VMS, static flips/accuracy, jump control -> `summary_*.csv` |
| `validate_estimator.py` | Sec. 6.1: estimator bias (Table 6.1, Fig. 6.1) and power (Fig. 6.2) |
| `bench_mitigation.py`, `sens_anchorguard.py` | Sec. 6.2: Table 6.2 / Fig. 6.3, Table 6.3 |
| `run_all.py` | One-command real-VLM pipeline (data -> tau calibration -> runs -> evaluation), split across GPUs |
| `gen_natural.py` | GPU generators: DiffMorpher S2/S3, SDEdit S4 |
| `notebooks/kaggle_run_all.ipynb` | Runs `run_all.py` on a free Kaggle 2xT4 (or Colab) GPU |
| `legacy/` | First-round scripts that produced `results/real_*.jsonl` (kept for provenance; superseded) |

## CPU quick start (simulations, S1, evaluation)

```bash
pip install numpy scipy pillow matplotlib
python -c "from hysteresis_vlm.stimuli import generate_s1 as g; g('data')"
python run_experiment.py --family S1 --backend sim --kv 0.3 --kt 1.0 --sigma 0.5 \
    --protocols P0,P1,P2 --ablations A0,A1,A2,A3 --mitigations hdd,anchor --jump --out results/sim_S1.jsonl
python evaluate.py results/sim_S1.jsonl --out results/summary_sim.csv
python validate_estimator.py && python bench_mitigation.py && python sens_anchorguard.py
```
Everything above finishes in well under a minute on a laptop.

## Real VLMs (GPU)

Open `notebooks/kaggle_run_all.ipynb` on Kaggle (GPU T4 x2, Internet on) and *Save & Run All*. It downloads
Qwen2.5-VL-3B and CLIP, builds S1 / S2lite / static scenes, calibrates the AnchorGuard threshold on static
scenes only, runs all conditions, and leaves `hysteresis_results.zip` in the Output tab. Unzip it into this
folder and run `python evaluate.py results/qwen3b_*.jsonl --out results/summary_qwen3b.csv`.
Locally with a CUDA GPU (>= 16 GB for 3B, 24 GB or two 16 GB cards for 7-8B):

```bash
pip install -r requirements.txt
python run_all.py --stages data,calibrate,core,eval --model Qwen/Qwen2.5-VL-3B-Instruct --tag qwen3b --gpus 1
python run_all.py --stages core,eval --model Qwen/Qwen2.5-VL-7B-Instruct --tag qwen7b --gpus 0 --families S2lite,STATIC
```

## Data and licences

`data/` is generated and not committed. S1 is rendered by `stimuli.py`. S2lite uses AFHQ
(`huggan/AFHQ`, CC BY-NC 4.0; cite Choi et al., StarGAN v2, CVPR 2020) and is a pixel cross-dissolve,
**not** DiffMorpher: intermediate frames show two overlaid animals. `gen_natural.py` builds the DiffMorpher
S2/S3 and SDEdit S4 families described in the report (Stable Diffusion licence applies).
