"""Independently check first-road fit/held partitions, full menus and frozen picks."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

from collect_public_afterstate_menus import stable
from train_planning_v2 import save
import train_first_road_outcome_rank as t
from screen_first_road_outcome_rank import PIN_MODEL, summarize


def require(condition,message):
    if not condition:
        raise ValueError(message)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--screen",type=Path)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    data={}
    for k,expected in r["hashes"].items():
        raw=a.report.with_suffix(".model.json" if k=="model" else f".{k}.json.gz").read_bytes()
        require(sha256(raw).hexdigest()==expected,k+" digest")
        data[k]=json.loads(raw if k=="model" else decompress(raw))
    seed=r["meta"]["seed"]
    plan={k:[(seed+shift+i,i%6,s,u) for i in range(n) for s in range(4) for u in (False,True)]
          for k,shift,n in (("fit",0,18),("hold",2000,12))}
    require(stable(plan)==r["meta"]["plan_sha256"],"Plan mismatch")
    rebuilt={k:t.fit(data["fit"],m["port_fraction"]) for k,m in data["model"].items()}
    require(rebuilt==data["model"],"Not reproducible from fit partition")
    futures=set()
    n=0
    fit_routes={"false":0,"true":0}
    for k in plan:
        for row,job in zip(data[k],plan[k],strict=True):
            require(tuple(row[f] for f in ("seed","order","seat","strict"))==job,"Wrong source rotation")
            require(len(row["actions"]) in (2,3),"Unexpected menu length")
            require(len({x["edge"] for x in row["actions"]})==len(row["actions"]),"Duplicate road")
            if k=="fit":
                require(row["picks"]=={} and row["ids"]==list(range(len(row["actions"]))),"Fit menu pruned")
                fit_routes[str(row["strict"]).lower()]+=len({tuple(x["targets"]) for x in row["actions"]})>1
            else:
                picks=t.selects(row["actions"],rebuilt)
                require(row["picks"]==picks and row["ids"]==sorted({0,*picks.values()}),"Changed hold picks")
            require(len(row["y"])==t.TAPES,"Tape count")
            for i,(tape,outputs) in enumerate(zip(row["keys"],row["y"],strict=True)):
                require(tape==int(stable("opening-road-outcome-v1",job[0],job[2],job[3],i)[:15],16)
                        and tape not in futures,"Tape collision or mismatch")
                futures.add(tape)
                require(len(outputs)==len(row["ids"]),"Branch count")
                for j, (win,port_turn,finish) in zip(row["ids"],outputs,strict=True):
                    require(win in (0,1) and (port_turn is None or
                            (row["actions"][j]["targets"] and 0<=port_turn<=min(finish,t.TURN_LIMIT))),
                            "Port event not supported")
                    n+=1
    require(n==r["branches"] and t.report(data["hold"],rebuilt)==r["held"],"Totals mismatch")
    screen_result=None
    if a.screen:
        screen=json.loads(a.screen.read_text())
        raw=a.screen.with_suffix(".raw.json.gz").read_bytes()
        require(sha256(raw).hexdigest()==screen["raw_sha256"] and screen["model"]==PIN_MODEL==r["hashes"]["model"],
                "Screen hash or checkpoint mismatch")
        raw=json.loads(decompress(raw))
        for k,(start,count,strict) in screen["phases"].items():
            expected=[[start+i,i%6,s,strict,c] for i in range(count) for s in range(4) for c in (False,True)]
            require([x[:5] for x in raw[k]]==expected,"Screen rotations mismatch")
            require(all(w in (0,1) and u in (0,1) and w+u<=1 and e in (0,1) and (c or not e)
                        for _,_,_,_,c,w,u,_,e in raw[k]),"Screen outcome or edit mismatch")
            require(json.loads(json.dumps(summarize(raw[k])))==screen["groups"][k],"Screen totals mismatch")
        screen_result=dict(games=sum(map(len,raw.values())),advance=screen["advance_to_mirror"])
    save(a.output,dict(verified=True,branches=n,distinct_futures=len(futures),fit_route_differences=fit_routes,
                       screen=screen_result))


if __name__=="__main__":
    main()
