cd /Users/mac/Desktop/research
.venv/bin/python -I run_real.py --seqs red_blue_00,red_blue_01 --conds anchor_F,anchor_B --tau 0.03 --out results/real_S1_tau003.jsonl > results/real_S1_tau003.log 2>&1
.venv/bin/python -I run_real.py --seqs red_blue_00,red_blue_01 --conds hdd_F,hdd_B --out results/real_S1.jsonl > results/real_S1_hdd.log 2>&1
echo done > results/chain3.done
