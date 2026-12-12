cd /Users/mac/Desktop/research
while [ ! -f results/chain.done ]; do sleep 15; done
grep '"cond": "iso"' results/real_S1.jsonl > results/real_S1_tau003.jsonl
.venv/bin/python -I run_real.py --seqs red_blue_00,red_blue_01,red_blue_02,red_blue_03,red_blue_04 --conds anchor_F,anchor_B --tau 0.03 --out results/real_S1_tau003.jsonl > results/real_S1_tau003.log 2>&1
.venv/bin/python -I run_real.py --seqs red_blue_00,red_blue_01,red_blue_02,red_blue_03,red_blue_04 --conds hdd_F,hdd_B --out results/real_S1.jsonl > results/real_S1_hdd.log 2>&1
echo done > results/chain2.done
