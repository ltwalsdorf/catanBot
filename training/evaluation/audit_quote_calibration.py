from pathlib import Path
import argparse,gzip,json,math
from collections import defaultdict
p=argparse.ArgumentParser()
p.add_argument("report",type=Path)
p.add_argument("--fit",type=Path,help="Detached fit rows gzip, if given")
a=p.parse_args()
report=json.loads(a.report.read_text());w=report["fit"]["selected_weights"]
fit=json.loads(gzip.decompress(a.fit.read_bytes())) if a.fit else report["fit_rows"]
out=defaultdict(list)
for _,i,_,strict,series in fit:
    if i%5!=0:continue
    for _,vp,rows in series:
        for x,p,y,r,aff,a in rows:
            uncal=1/(1+math.exp(-max(-24,min(24,sum(u*v for u,v in zip(x,w))))))
            if vp>=8:
                out["all_8_9"].append((p,uncal,y))
                out["strict_8_9" if strict else "ordinary_8_9"].append((p,uncal,y))
                d=sum(a[1])-sum(a[2]);out["late_payer" if d>0 else "late_receiver" if d<0 else "late_even"].append((p,uncal,y))
def calc(r):
    return {"offers":len(r),"accepted":sum(y for _,_,y in r),
            "brier_prior":sum((p-y)**2 for p,q,y in r)/len(r),
            "brier_fitted":sum((q-y)**2 for p,q,y in r)/len(r)}
print(json.dumps({k:calc(r) for k,r in out.items() if r},indent=2))
