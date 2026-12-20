"""Fixed first-road port preference on two independent 1,008-game panels."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from audit_first_port_road import network
from planning_first_port_road import ARCH, options
from run import Simulation
from simulator import bank_rate
import train_discard_horizon as core
from train_first_port_road import init
from train_planning_v2 import save
from validate_strong import ORDERS

CHAMP="planning-robust-evolution-70"
PIN="be57a94d82ebab00aa8c2f4fb9cb51b610ec8737d13ad8601e1ebede90aee13d"
START={"ordinary":44754000,"conservative":44756000}
BOARDS=252
CONFIG={"quality":False,"weight":1.5}


def game(cfg,seed,seat,order,strict):
    s=Simulation(seed,core.seats_for(cfg,seed,seat,ORDERS[order],strict),resource_observers=True)
    g=s.game
    ports={x for a,b,_ in g.board.ports for x in (a,b)}
    first=road=second=distance=None
    paid_port=first_side_port=port_trade=False
    for _ in range(20000):
        if g.winner is not None:
            break
        bot,v=s.decision()
        a=bot.choose(v)
        if v.seat==seat:
            if a.kind=="settlement":
                dest=a.args[0]
                if v.phase=="setup_settlement":
                    if first is None:
                        first=dest
                    else:
                        second=dest
                elif v.turn<=32 and dest in ports:
                    paid_port=True
                    first_side_port=first_side_port or (
                        dest in network(g,seat,first) and dest not in network(g,seat,second))
            elif a.kind=="road" and v.phase=="setup_road" and road is None:
                road=a.args[0]
                _,_,distance=options(v,road,False)
            elif a.kind=="bank" and v.turn<=32 and bank_rate(v.board.ports,v.buildings,seat,a.args[0])<4:
                port_trade=True
        s.advance(a)
    if g.winner is None or first is None or road is None:
        raise RuntimeError("Incomplete game")
    return dict(won=g.winner==seat,vp=g.score(seat,True),first=first,road=road,distance=distance,
                paid_port=paid_port,first_side_port=first_side_port,port_trade=port_trade)


def compare(configs,seed,order,strict):
    rows=[]
    for seat in range(4):
        pair={name:game(cfg,seed,seat,order,strict) for name,cfg in configs.items()}
        a,b=pair["candidate"],pair["incumbent"]
        if a["first"]!=b["first"]:
            raise RuntimeError("The first settlement must stay fixed")
        if a["road"]!=b["road"] and not (a["distance"] is not None and
              (b["distance"] is None or a["distance"]<b["distance"])):
            raise RuntimeError("Road change did not shorten a port route")
        rows.append(pair)
    return dict(seed=seed,seats=rows)


def worker(configs,strict,spec):
    return compare(configs,*spec,strict)


def summarize(rows,start):
    pairs=[pair for r in rows for pair in r["seats"]]
    summaries={name:[[r["seed"],sum(p[name]["won"] for p in r["seats"]),4,0,
                      sum(p[name]["vp"] for p in r["seats"])] for r in rows]
               for name in ("incumbent","candidate")}
    stats=core.describe(summaries,start,BOARDS)
    stats.pop("results")
    stats["first_road_changes"]=sum(p["candidate"]["road"]!=p["incumbent"]["road"] for p in pairs)
    stats["port_mechanism"]={k:dict(
        route_within_two=sum(p[k]["distance"] in (1,2) for p in pairs),
        paid_port_by_32=sum(p[k]["paid_port"] for p in pairs),
        first_side_port_by_32=sum(p[k]["first_side_port"] for p in pairs),
        port_trade_by_32=sum(p[k]["port_trade"] for p in pairs))
        for k in summaries}
    return stats


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    out=a.output
    out.parent.mkdir(parents=True,exist_ok=True)
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_bytes())}
    raw,graph=[(docs/cat[k]["path"]).read_bytes() for k in (CHAMP,"graph-imitation")]
    if sha256(raw).hexdigest()!=PIN:
        raise RuntimeError("Exact incumbent required")
    base=json.loads(raw)
    configs={"incumbent":base,"candidate":{**base,"architecture":ARCH,"first_port_road":CONFIG}}
    meta=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),starts=START,
              boards=BOARDS,candidate=configs["candidate"],ruleset="classic-knight-preroll-v1",
              pins={k:sha256(v).hexdigest() for k,v in dict(champion=raw,graph=graph,
                  simulator=Path("simulator.py").read_bytes(),asp=Path("training/policies/planning_first_port_road.py").read_bytes(),
                  evaluator=Path(__file__).read_bytes()).items()})
    report=json.loads(out.read_bytes()) if out.exists() else dict(meta)
    if any(report.get(k)!=v for k,v in meta.items()):
        raise RuntimeError("Mismatched checkpoint")
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),base,graph)) as pool:
        for name,seed in START.items():
            if name in report:
                continue
            ck=out.with_suffix(f".{name}-partial.json")
            rows=json.loads(ck.read_bytes()) if ck.exists() else []
            assert [r["seed"] for r in rows]==list(range(seed,seed+len(rows)))
            work=partial(worker,configs,name=="conservative")
            for row in pool.map(work,((seed+i,i%6) for i in range(len(rows),BOARDS)),chunksize=1):
                rows.append(row)
                if len(rows)%24==0:
                    save(ck,rows)
                    print(name,len(rows)*4,"games per policy",flush=True)
            assert len(rows)==BOARDS
            raw=out.with_suffix(f".{name}.json.gz")
            raw.write_bytes(gzip.compress(json.dumps(rows,separators=(",",":")).encode(),mtime=0))
            report[name]={**summarize(rows,seed),"rows_sha256":sha256(raw.read_bytes()).hexdigest()}
            save(out,report)
            ck.unlink(missing_ok=True)
            print(name,report[name],flush=True)
    report["status"]="complete"
    save(out,report)


if __name__=="__main__":
    main()
