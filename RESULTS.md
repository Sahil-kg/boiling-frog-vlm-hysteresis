# Results: what was actually run (Dec 2026)

All numbers below come from code in this folder. Section 1 numbers: `validate_estimator.py`, `bench_mitigation.py`,
`sens_anchorguard.py` (formerly `exp_sim.py`; outputs verified identical after the split) and `run_experiment.py` +
`evaluate.py` with the simulated backend. Section 2 numbers: `legacy/run_real.py`; re-scored with the current
`evaluate.py` via `legacy/convert_legacy.py` (identical values). The code was written from the report's equations; no earlier code existed, so the report's
Tables 6.1-6.3 could not be "re-run" and are **not reproduced exactly** (see section 1).

## 0. Scope actually covered
| Item in report | Status |
|---|---|
| S1 dataset (20 seq, 420 frames) | Generated (`data/S1`) |
| Simulated validation (Tables 6.1-6.3, power, S1 pipeline test) | Run, CPU, 5 s total |
| S2 objects | **Substitute**: 12 real AFHQ cat->dog photos, pixel cross-dissolve (NOT DiffMorpher; needs GPU). Source: HF `huggan/AFHQ` |
| S3 scenes, S4 hazards, static-noise real VLM runs, human pilot | **Not run** |
| Real VLMs | **Qwen2.5-VL-3B-Instruct only** (fp16, Apple M1 Pro 16 GB, 224x224 px). The 7B/8B models in the report do not fit this machine; InternVL3 / LLaVA-OV not run |
| Kaggle | Not used in round 1. Round 2 is prepared as `notebooks/kaggle_run_all.ipynb` (see section 5) |
| Toolkit vs report Table 7.1 | Restructured (Dec 12) so every module/command named in the report exists |

## 1. Simulated observer (computed)
| Report claim | Reproduced? | Measured here |
|---|---|---|
| Raw first-switch bias at H=0: -0.11 to -0.13 | Partly | log-prob s=1.5: -0.111 (matches); sampled R=5: -0.056 (report -0.125) |
| Corrected bias ~0 / max error 0.013 | log-prob yes; **sampled no** | log-prob max err 0.002/0.006; sampled R=5 max err 0.086 |
| Power: kappa=0.5 -> 86% @N=15, 93% @N=20 | **No** | 45% @N=15, 51% @N=20, 69% @N=30, 88% @N=60 |
| Power: kappa=1.0 -> 98% @N=10 | **No** | 71% @N=10, 95% @N=20, ~100% @N=30 |
| Wilcoxon false-positive 7.3% | n/a | 5.7% (N=30); sign-flip permutation 5.3% |
| Width: full history 0.142 -> AnchorGuard 0.004 (97%) | Direction yes | 0.183 -> 0.011 (94%) |
| Flips static: full 1.01, none 5.10, AG 1.08 | Pattern yes, values no | full 0.19, none 2.32, AG 0.22 |
| Accuracy static: 0.949 / 0.847 / 0.947 | Pattern yes | 0.975 / 0.910 / 0.976 |
| HDD always-on == no history | Yes, but by construction | identical (grey probe is noiseless in the simulator) |

Why sampled recovery fails: the 2*kappa/beta reference is exact only without noise. At sigma=1 with sampled
answers the corrected estimate is ~0.6x the true width at large |kappa| (e.g. kappa=1.5: true 0.220, est 0.135),
though it is unbiased at kappa=0 and monotone in kappa. The sentence "isolated-frame fix solves this in all cases"
should be limited to log-prob readouts.

Simulator details the report did not specify were chosen by me (b~N(.5,.06^2), beta~U(10,18), static-scene offset
U(.05,.25) from 0.5, sigma=1, orthogonal-class 32-d embedding). The gap to the report's numbers comes from these.

S1 end-to-end test (kv=.3, kt=1, sigma=.5, 20 seq) through the real pipeline (`run_experiment.py --backend sim`,
`results/summary_sim.csv`): A0 H=0.135 [0.116, 0.156]; A1 images-only 0.015; A2 answers-only 0.126; A3 flipped
-0.124; VMS 0.09; HDD -0.029, AnchorGuard -0.015. Static noisy S1 scenes (40): flips full 0.03, isolated 0.45,
HDD 0.60, AnchorGuard 0.03 (gate never opened). Jump control: 100% correct after the jump (sim has no copy bias).
(First-round vectorised version: 0.152 [0.131,0.174] / 0.031 / -0.121 / VMS 0.13; 300-replicate mean 0.14 / 0.023 /
-0.107; VMS 0.07.) Both match the report's 0.137/0.034/-0.094/0.12 in size.

## 2. Real VLM: Qwen2.5-VL-3B (measured, small n)
Validity filter (P(B)<0.1 at alpha=0, >0.9 at alpha=1) on isolated frames:
* S1: **5/20 pass** (all red->blue). circle->square never exceeds P=0.86 at the square end; wide->tall and
  left->right bars are flat (P~0.2) at 224 px. These continua are unusable for this model/resolution.
* S2 (cat->dog): 12/12 pass.

Corrected hysteresis width H (alpha_F - alpha_B, minus isolated; isolated H0=0 because greedy decoding is deterministic):

| Condition | S1 red->blue, n=2 (seq 00, 01) | S2 cat->dog, n=12 |
|---|---|---|
| A0 full history | 0.687, 1.000 (mean 0.844) | **mean 0.892, 95% CI [0.829, 0.956]**; Wilcoxon p=2.4e-4, sign-flip p=2e-4 |
| A1 images only | 0.594, 0.857 | not run |
| A2 answers only | 0.236, 0.126 | not run |
| A3 flipped answers | -0.577, -0.413 | not run |
| AnchorGuard tau=0.10 | 0.676, 0.721 (mean 0.698) | not run |
| AnchorGuard tau=0.03 | 0.660, 0.668 (mean 0.664) | not run |
| HDD always-on | 0.500, 0.661 (mean 0.580) | not run |

Shapley (S1, n=2): phi_vis 0.69, phi_txt 0.15, VMS 0.82.

Interpretation, with caveats:
* Hysteresis is present and large, not small. H~0.9 means near lock-in: the model keeps repeating its earlier label,
  and on backward sweeps often still says "dog" or "blue" at alpha=0. S2 forward sweeps never switch in 11/12
  sequences. This is ~10x the report's projected 0.07-0.11 (Table 6.4) and contradicts the abstract's
  "larger VLMs do not display hysteresis". It is only one 3B model; do not generalise to 7B/8B.
* The A1 "images only" condition (consecutive user turns, no replies) may reflect multi-image confusion / position
  bias [28] rather than visual memory, so the VMS split is confounded. Also n=2.
* AnchorGuard does **not** transfer: 0.844 -> 0.698 (tau .10) / 0.664 (tau .03); HDD 0.580. None removes
  the lock-in. The grey-probe contrast does not capture what drives this model's repetition.
* tau=0.03 run caveat: with s=0.03 the gate is sigmoid(-1)=0.27 open even at zero drift, so that run is partly
  "HDD at lambda~0.3", not a sharp gate. Round 2 calibrates tau on static scenes and uses s=tau/4.
* The gate is mis-calibrated for real CLIP: red->blue CLIP drift to the anchor peaks at ~0.08 (circle->square ~0.06),
  below tau=0.10, so the gate opens <=37%. tau=0.03 was chosen from that drift measurement, not by searching on
  outcomes, but it was only tried on the same two sequences (no held-out tuning).
* Not done: label-flip rate / accuracy on real static scenes (so AnchorGuard's "no-flicker" claim is untested on
  a real VLM), D on S4, other prompts, sampling-based confidence intervals.
* Other caveats: cross-dissolve morphs show two overlaid animals (a ghosting artefact DiffMorpher avoids);
  224 px instead of 448 px; fp16 on MPS; AFHQ is CC BY-NC 4.0 (cite StarGAN v2, not just the mirror).

## 3. Edits the report needs before submission
1. Table 2.1 / 6.x: label sim numbers as simulator output; replace the unspecified-observer claims with the values above.
2. Abstract and Sec. 6.3/6.4 "predicted" widths: the one real measurement (3B) is H~0.9. Drop "do not display hysteresis".
3. Sec. 5.3: say tau=0.10 is for the simulated embedding; real CLIP drift on these stimuli is <0.09.
4. State that only Qwen2.5-VL-3B, S1(red-blue, n=2) and S2-lite (n=12, cross-dissolve) were run on real data.
5. Sec. 6.1 sampled-readout claim and power numbers (86%/93%/98%) need replacing with section 1.
6. Authors' statement "Shivansh... implemented the toolkit": make sure whoever submits can explain this code.

## 4. Files
Simulation: `results/sim_estimator.json` (Table 6.1, power), `results/sim_mitigation.json` (Table 6.2),
`results/sim_sensitivity.json` (Table 6.3), `results/s1_sim.json` (round-1 S1 test), `results/sim_S1.jsonl`,
`results/sim_STATIC_S1.jsonl`, `results/summary_sim.csv`, `figures/fig6{1,2,3}*.png`.
Real VLM round 1: `results/real_S1*.jsonl`, `results/real_S2*.jsonl` (raw), `results/qwen3b_224_legacy.jsonl`
(converted), `results/summary_qwen3b_224_legacy.csv`. `data/` is regenerated by the scripts (not committed).

## 5. Still pending (needs a GPU; prepared, not yet run)
`notebooks/kaggle_run_all.ipynb` runs, on Kaggle 2xT4, Qwen2.5-VL-3B at 448 px on:
* S2lite, 30 cat->dog sequences: A0-A3, HDD, AnchorGuard (tau 0.10 and tau calibrated on static scenes), jump control
* 60 static noisy scenes (from S2lite, alpha 0.35/0.65, pixel noise sd 0.08, 4 px jitter): flips/accuracy for
  isolated, full history, HDD, AnchorGuard -- the real-VLM test of the "no flicker" claim
* S1, all 20 sequences isolated, full conditions on those passing the validity filter (448 px may rescue shapes)
Optional switches: Qwen2.5-VL-7B, InternVL3-8B-hf, LLaVA-OV-7B-hf, DiffMorpher S2/S3 + SDEdit S4.
GPU code paths were smoke-tested on this Mac with tiny random-weight Qwen2.5-VL and InternVL checkpoints
(load, chat history, HDD, AnchorGuard+CLIP, jump, evaluation). LLaVA-OV and `gen_natural.py` are untested.
Not doable by code: the human pilot (needs participants and ethics approval).
