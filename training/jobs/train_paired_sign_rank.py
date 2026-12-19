"""Compare reproducible-sign targets with equal-design pooled paired outcomes."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

import train_coverage_first_rank as core
import train_phase_adapter_rank as panel
from train_planning_v2 import save

SEED = 43447000
BOARDS = 84
TAPES = 8
MARGIN = .04


def deltas(position):
    return np.asarray([b[0] - a[0] for a, b in position["rollouts"]])


def tape_halves(position):
    y = deltas(position)
    return float(np.mean(y[:len(y)//2])), float(np.mean(y[len(y)//2:]))


def targets(position):
    a, b = tape_halves(position)
    return (a+b)/2, float(np.sign(a))*min(abs(a), abs(b)) if a*b > 0 else 0.


def fit(rows):
    pp = [r["position"] for r in rows]
    x = np.asarray([p["x"] for p in pp])
    center = x.mean(axis=0)
    scale = np.maximum(.1, x.std(axis=0))
    a = np.c_[np.ones(len(x)), (x-center)/scale]
    y = np.asarray([targets(p) for p in pp])
    penalty = np.full(a.shape[1], .35)
    penalty[0] = .0875
    w = np.linalg.solve(a.T@a/len(a)+np.diag(penalty), a.T@y/len(a))
    # Equalize only on fitting menus; held outcomes cannot affect the threshold.
    rms = np.sqrt(np.mean((a@w)**2,axis=0))
    factor = min(8., float(rms[0]/rms[1])) if rms[1] > 0 else 1.
    return dict(center=center.tolist(), scale=scale.tolist(),
                pooled=w[:,0].tolist(), repeat=w[:,1].tolist(), repeat_factor=factor)


def prediction(position, model, key):
    x = np.r_[1.,(np.asarray(position["x"])-model["center"])/model["scale"]]
    return float(x@model[key])*(model["repeat_factor"] if key=="repeat" else 1.)


def metrics(rows, model):
    out = {}
    for strict in (False, True):
        pp = [r["position"] for r in rows if r["strict"]==strict]
        a = [prediction(p,model,"pooled") for p in pp]
        b = [prediction(p,model,"repeat") for p in pp]
        n = sum(z>=MARGIN for z in b)
        top = set(sorted(range(len(pp)),key=lambda i:(-a[i],i))[:n])
        c = Counter()
        for j,p in enumerate(pp):
            y = deltas(p)
            left,right = tape_halves(p)
            c["menus"] += 1
            c["pairs"] += len(y)
            c["tapes_agree_nonzero"] += left*right > 0
            c["tapes_conflict"] += left*right < 0
            c["tapes_one_zero"] += (left==0) != (right==0)
            c["anchor"] += sum(pair[0][0] for pair in p["rollouts"])
            for key,use in dict(always=True, pooled=a[j]>=MARGIN,
                                repeat=b[j]>=MARGIN, pooled_same_count=j in top).items():
                c[key+"_edits"] += use
                c[key+"_lift"] += int(y.sum())*use
                c[key+"_first"] += int(y[:len(y)//2].sum())*use
                c[key+"_second"] += int(y[len(y)//2:].sum())*use
            c["repeat_differs_from_pooled_same_count"] += (b[j]>=MARGIN)!=(j in top)
        out[str(int(strict))] = {k:int(v) for k,v in c.items()}
    return out


def gate(metrics):
    return all(c["repeat_edits"]>=6 and c["repeat_differs_from_pooled_same_count"]>=6
               and c["repeat_lift"]>=max(0,c["always_lift"],c["pooled_lift"],c["pooled_same_count_lift"])+3
               and min(c["repeat_first"],c["repeat_second"])>=0
               for c in metrics.values())


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    args = ap.parse_args()
    d=Path("docs")
    cat={r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    config,graph=[(d/cat[k]["path"]).read_bytes() for k in (core.CONTROL,"graph-imitation")]
    if sha256(config).hexdigest()!=core.PIN:
        raise ValueError("Wrong incumbent")
    report=dict(seed=SEED,boards=BOARDS,tapes=TAPES,margin=MARGIN,files={},coverage={},gate=False,
                base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                pins={k:sha256(b).hexdigest() for k,b in dict(champion=config,graph=graph,
                    simulator=Path("simulator.py").read_bytes(),job=Path(__file__).read_bytes(),
                    panel=Path(panel.__file__).read_bytes()).items()})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.workers,initializer=core.core.init,
                             initargs=(str(d/"runtime"),json.loads(config),graph)) as pool:
        for fold,off in (("fit",0),("hold",2000)):
            jobs=[(SEED+off+i,i%6,p,b) for i in range(BOARDS) for p in range(4) for b in (False,True)]
            rows=list(pool.map(panel.census,jobs,chunksize=2))
            report["files"][fold+"_census"]=core.write_raw(args.output.with_suffix(f".{fold}-census.json.gz"),rows)
            report["coverage"][fold]=panel.coverage(rows)
            chosen=panel.select(rows,fold)
            print(fold,report["coverage"][fold],"selected",len(chosen),flush=True)
            if not chosen:
                report["decision"]=f"{fold}: insufficient independent coverage"
                break
            labels=list(pool.map(panel.label,((r,TAPES) for r in chosen),chunksize=1))
            report["files"][fold+"_labels"]=core.write_raw(args.output.with_suffix(f".{fold}-labels.json.gz"),labels)
            if fold=="fit":
                model=fit(labels)
                path=args.output.with_suffix(".model.json")
                save(path,model)
                report["files"]["model"]=sha256(path.read_bytes()).hexdigest()
            report[fold]=metrics(labels,model)
            print(fold,report[fold],flush=True)
            if fold=="hold":
                report["gate"]=gate(report[fold])
                report["decision"]="Advance to prospective full-game screen" if report["gate"] else "Reproducible-sign target did not clear paired gate"
    save(args.output,report)


if __name__=="__main__":
    main()
