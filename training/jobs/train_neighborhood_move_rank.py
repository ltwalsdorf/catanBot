"""Compare a local residual correction to the same pooled economic move ranker."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np
import train_phase_adapter_rank as menus
from train_expert_disagreement import fit, predict
from train_planning_v2 import save

SEED = 44247000
CORE = menus.core
K = 12
MARGIN = .04
HEADS = ("ridge", "neighbors", "rotated")


def train(rows):
    ridge = fit(rows)
    center, scale = np.asarray(ridge["center"]), np.asarray(ridge["scale"])
    bank = []
    for row in rows:
        p = row["position"]
        z = (np.asarray(p["x"])-center)/scale
        bank.append(dict(board=row["seed"], family=p["family"], stage=p["stage"],
                         strict=row["strict"], z=z.tolist(),
                         residual=float(menus.target(p)-predict(ridge,p["x"]))))
    for key in {(r["strict"],r["family"],r["stage"]) for r in bank}:
        pool = [r for r in bank if (r["strict"],r["family"],r["stage"])==key]
        for i,r in enumerate(pool):
            r["rotated"] = pool[(i+1)%len(pool)]["residual"]
    return dict(ridge=ridge, bank=bank)


def scores(row, model):
    p = row["position"]
    base = predict(model["ridge"],p["x"])
    z = (np.asarray(p["x"])-model["ridge"]["center"])/model["ridge"]["scale"]
    ranked = sorted(((float(np.mean((z-r["z"])**2))+.25*(p["stage"]!=r["stage"]),i,r)
        for i,r in enumerate(model["bank"]) if r["family"]==p["family"]
        and r["strict"]==row["strict"] and r["board"]!=row["seed"]),
        key=lambda item:item[:2])
    used=set()
    corrections=np.zeros(2)
    weight=4.
    for d,_,r in ranked:
        if r["board"] in used:
            continue
        used.add(r["board"])
        w=1/(1+d)
        weight+=w
        corrections+=w*np.array([r["residual"],r["rotated"]])
        if len(used)==K:
            break
    return dict(zip(HEADS,[base,*(base+corrections/weight)],strict=True))


def evaluate(rows,model):
    out={}
    for strict in (False,True):
        c=Counter()
        for row in rows:
            if row["strict"]!=strict:
                continue
            p=row["position"]
            sc=scores(row,model)
            use={k:int(v>=MARGIN) for k,v in sc.items()}
            c["positions"]+=1
            c["vs_ridge"]+=use["neighbors"]!=use["ridge"]
            c["vs_rotated"]+=use["neighbors"]!=use["rotated"]
            for k in HEADS:
                c[k+"_edits"]+=use[k]
                c[k+"_squared_error"]+=(sc[k]-menus.target(p))**2
            pairs=p["rollouts"]
            for i,ab in enumerate(pairs):
                c["pairs"]+=1
                c["anchor"]+=ab[0][0]
                c["always"]+=ab[1][0]
                for k,j in use.items():
                    c[k]+=ab[j][0]
                    c[k+("_first" if i<len(pairs)//2 else "_second")]+=ab[j][0]-ab[0][0]
        out[str(int(strict))]=dict(c)
    return out


def clears_gate(held):
    return all(d["vs_ridge"]>=6 and d["vs_rotated"]>=6 and
               d["neighbors"]>=max(d[k] for k in ("anchor","always","ridge","rotated"))+2
               and min(d["neighbors_first"],d["neighbors_second"])>=0 for d in held.values())


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    args=ap.parse_args()
    out=args.output
    out.parent.mkdir(parents=True,exist_ok=True)
    d=Path("docs")
    cat={r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    config,graph=[(d/cat[k]["path"]).read_bytes() for k in (CORE.CONTROL,"graph-imitation")]
    if sha256(config).hexdigest()!=CORE.PIN:
        raise ValueError("Wrong incumbent")
    report=dict(seed=SEED,boards=menus.BOARDS,quotas=menus.QUOTA,tapes=menus.TAPES,
                files={},coverage={},gate=False,
                base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                pins={k:sha256(b).hexdigest() for k,b in dict(champion=config,graph=graph,
                    simulator=Path("simulator.py").read_bytes(),job=Path(__file__).read_bytes()).items()})
    with ProcessPoolExecutor(args.workers,initializer=CORE.core.init,
                             initargs=(str(d/"runtime"),json.loads(config),graph)) as pool:
        for fold,off in (("fit",0),("hold",2000)):
            jobs=[(SEED+off+i,i%6,p,b) for i in range(menus.BOARDS) for p in range(4) for b in (False,True)]
            rows=list(pool.map(menus.census,jobs,chunksize=2))
            report["files"][fold+"_census"]=CORE.write_raw(out.with_suffix(f".{fold}-census.json.gz"),rows)
            report["coverage"][fold]=menus.coverage(rows)
            chosen=menus.select(rows,fold)
            print(fold,report["coverage"][fold],"selected",len(chosen),flush=True)
            if not chosen:
                report["decision"]=f"{fold}: insufficient coverage"
                break
            labels=list(pool.map(menus.label,((r,menus.TAPES[fold]) for r in chosen),chunksize=1))
            report["files"][fold+"_labels"]=CORE.write_raw(out.with_suffix(f".{fold}-labels.json.gz"),labels)
            if fold=="fit":
                model=train(labels)
                path=out.with_suffix(".model.json")
                save(path,model)
                report["files"]["model"]=sha256(path.read_bytes()).hexdigest()
            report[fold]=evaluate(labels,model)
            print(fold,report[fold],flush=True)
            if fold=="hold":
                report["gate"]=clears_gate(report[fold])
                report["decision"]="Advance to prospective full-game test" if report["gate"] else "Neighbors did not clear paired gate"
    save(out,report)


if __name__=="__main__":
    main()
