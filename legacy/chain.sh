cd /Users/mac/Desktop/research
.venv/bin/python -I run_real.py --seqs red_blue_00,red_blue_01,red_blue_02,red_blue_03,red_blue_04 --conds full_F,full_B,txt_F,txt_B,anchor_F,anchor_B,img_F,img_B,flip_F,flip_B --out results/real_S1.jsonl > results/real_S1.log 2>&1
.venv/bin/python -I run_real.py --family S2 --conds iso --out results/real_S2.jsonl > results/real_S2_iso.log 2>&1
echo CHAIN_DONE > results/chain.done
