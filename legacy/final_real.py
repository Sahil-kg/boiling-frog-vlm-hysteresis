import sys, json, collections; sys.path.insert(0,'.')
import numpy as np
from hysteresis_vlm import metrics as M
R=collections.defaultdict(dict)
for f in ["results/real_S1.jsonl","results/real_S1_tau003.jsonl"]:
    for l in open(f):
        r=json.loads(l); c=r["cond"]
        if "tau003" in f and c.startswith("anchor"): c=c.replace("anchor","anchor03")
        R[r["seq"]][c]=np.array(r["P"])[None]
seqs=["red_blue_00","red_blue_01"]
conds=["full","img","txt","flip","anchor","anchor03","hdd"]; res={}; sw={}
print(f"{'cond':10s}"+"".join(f"{s:>14s}" for s in seqs)+"      mean   (alphaF, alphaB) per seq")
for c in conds:
    hs=[];ab=[]
    for s in seqs:
        F,B,I=R[s][c+"_F"],R[s][c+"_B"],R[s]["iso"]
        hs.append(float(M.width_corr(F,B,I,I)[0])); ab.append((round(float(M.switch_fwd(F)[0]),2),round(float(M.switch_bwd(B)[0]),2)))
    res[c]=hs; sw[c]=ab; print(f"{c:10s}"+"".join(f"{h:14.3f}" for h in hs)+f"   {np.mean(hs):8.3f}  {ab}")
for s in seqs: print(s,"isolated switch alpha* =",round(float(M.switch_fwd(R[s]["iso"])[0]),3))
h=lambda c: np.mean(res[c]); pv,pt,vms=M.shapley(h("full"),h("img"),h("txt"),0.0); print("Shapley phi_vis,phi_txt,VMS",round(pv,3),round(pt,3),round(vms,3))
json.dump(dict(seqs=seqs,H=res,switch_points=sw,shapley=dict(phi_vis=pv,phi_txt=pt,VMS=vms)),open("results/real_S1_final.json","w"),indent=1)
s=seqs[0]
for k in ["iso","full_F","full_B","anchor_F","anchor_B","anchor03_F","anchor03_B","hdd_F","hdd_B"]:
    print(f"{k:11s}"," ".join(f"{p:.2f}" for p in R[s][k][0][::2]))
