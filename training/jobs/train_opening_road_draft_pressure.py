"""Compare geometry and public rival-draft forecasts for first-road ranking."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from board import road_expansion_sites
from collect_public_afterstate_menus import stable
from planning_snake import board_features, legal_mask, project
from train_planning_v2 import save
import train_first_road_outcome_rank as base

SEED=39347000
TAPES=3
BOARDS={"fit":18,"hold":12}
PRESSURE=("mean_short_port_loss","worst_short_port_loss","mean_short_site_loss","mean_best_pips_loss")


def intermediate(seat):
    return tuple(range(seat+1,4))+tuple(range(3,seat,-1))


def shadows(v):
    """Public hypothetical opponent settlements, never hidden placements or hands."""
    seq=intermediate(v.seat)
    if not seq:
        return [v.buildings]
    profile=board_features(v.board)
    mask=legal_mask(v.buildings)
    owners=[next((i for i,b in enumerate(v.buildings) if b and b[0]==s),None) for s in range(4)]
    out=[]
    for style in (0,1,2):
        _, steps=project(profile,mask,owners,seq,style)
        b=list(v.buildings)
        for s,i in steps:
            b[i]=(s,1)
        out.append(tuple(b))
    return out


def losses(v,edge,alternatives):
    profiles=board_features(v.board)
    present=next(i for i,b in enumerate(v.buildings) if b==(v.seat,1))
    owned_ports=set(profiles[present][2])

    def short(buildings):
        q=[s for s,d in road_expansion_sites(buildings,v.roads,v.seat,edge) if 1<=d<=2]
        return (sum(bool(set(profiles[s][2])-owned_ports) for s in q),len(q),
                max((sum(profiles[s][0]) for s in q),default=0))

    a=short(v.buildings)
    removed=[tuple(x-y for x,y in zip(a,short(b),strict=True)) for b in alternatives]
    return [sum(r[0] for r in removed)/len(removed),max(r[0] for r in removed),
            sum(r[1] for r in removed)/len(removed),sum(r[2] for r in removed)/len(removed)]


def view(rows,pressure):
    return [{**r,"x":r["x"] if pressure else r["x"][:-len(PRESSURE)]} for r in rows]


def selects(rows,models):
    return {name:base.selects(view(rows,name=="pressure"),{name:m})[name] for name,m in models.items()}


def fit(rows):
    return {name:base.fit([{**r,"actions":view(r["actions"],name=="pressure")} for r in rows],0.)
            for name in ("geometry","pressure")}


def roll(task):
    args,models=task
    seed,order,seat,strict=args
    sim,rows=base.opening(args)
    v=sim.game.view()
    worlds=shadows(v)
    for r in rows:
        r["x"].extend(losses(v,r["edge"],worlds))
    picks=selects(rows,models) if models else {}
    ids=sorted({0,*picks.values()}) if models else list(range(len(rows)))
    keys=[int(stable("opening-road-draft-pressure",seed,seat,strict,i)[:15],16) for i in range(TAPES)]
    memo=base.memory(sim)
    labels=[[base.branch(sim,memo,rows[j]["edge"],k,seat,rows[j]["targets"]) for j in ids] for k in keys]
    return dict(seed=seed,order=order,seat=seat,strict=strict,actions=rows,picks=picks,ids=ids,keys=keys,y=labels)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    d=Path("docs")
    cat={r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    champ,graph=[(d/cat[k]["path"]).read_bytes() for k in (base.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=base.PIN:
        raise ValueError("Incorrect incumbent")
    hashes={}
    models={}
    total=0
    with ProcessPoolExecutor(a.workers,initializer=base.init,initargs=(str(d/"runtime"),json.loads(champ),graph)) as pool:
        for fold,offset in (("fit",0),("hold",2000)):
            plan=[((SEED+offset+i,i%6,s,t),models) for i in range(BOARDS[fold]) for s in range(4) for t in (False,True)]
            rows=[]
            for r in pool.map(roll,plan,chunksize=1):
                rows.append(r)
                if len(rows)%24==0:
                    print(fold,len(rows),flush=True)
            hashes[fold]=base.write_raw(a.output.with_suffix(f".{fold}.json.gz"),rows)
            total+=sum(len(z) for r in rows for z in r["y"])
            if fold=="fit":
                models=fit(rows)
                save(a.output.with_suffix(".model.json"),models)
    held=base.report(rows,models)
    passed=all(r["metrics"]["pressure"]["edits"]>=8 and
               r["metrics"]["pressure"]["terminal"]>max(r["metrics"][k]["terminal"] for k in ("geometry","incumbent"))
               and all(x>y for x,y in zip(r["board_halves"]["pressure"],r["board_halves"]["incumbent"],strict=True))
               for r in held.values())
    save(a.output,dict(seed=SEED,boards=BOARDS,tapes=TAPES,hashes=hashes,held=held,branches=total,diagnostic_pass=passed,
                       features=[*base.FEATURES,*PRESSURE],base=check_output(["git","rev-parse","HEAD"],text=True).strip()))
    print(held,"pass:",passed,flush=True)


if __name__=="__main__":
    main()
