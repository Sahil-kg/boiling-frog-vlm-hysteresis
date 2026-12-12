# Legacy first-round scripts (superseded)

These produced `results/real_S1*.jsonl`, `results/real_S2.jsonl` and the first simulation run
(Qwen2.5-VL-3B, 224 px, fp16 on an Apple M1 Pro). They are kept unchanged for provenance and
import modules that have since moved, so they no longer run as-is. Their logic now lives in
`hysteresis_vlm/` (backends, protocols, hdd, anchorguard), `run_experiment.py`, `evaluate.py`,
`validate_estimator.py`, `bench_mitigation.py` and `sens_anchorguard.py`.

`convert_legacy.py` converts the old result files to the current schema
(`results/qwen3b_224_legacy.jsonl`); `evaluate.py` on that file reproduces every number in RESULTS.md section 2.
Note: in `results/real_S2*` the family was called S2; it is the AFHQ cross-dissolve set now named S2lite.
