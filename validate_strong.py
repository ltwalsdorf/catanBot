"""Independent release evaluator; the incumbent plays on both sides of the comparison."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import subprocess
import sys

from planning_v2 import LearnedPlanningBot, parameters
from run import simulate
from train_planning_v2 import paired, scores, save
from weighted_bot import PLANNING_WEIGHTS, WeightedBot


INCUMBENT = CANDIDATE = GRAPH = None
ORDERS = tuple(permutations(("incumbent", "graph", "frozen")))


def read_params(path):
    return parameters(json.loads(path.read_text())["parameters"])


def initialize(candidate, incumbent, runtime, graph_bytes):
    global INCUMBENT, CANDIDATE, GRAPH
    from os import environ
    environ.setdefault("OPENBLAS_NUM_THREADS","1")
    environ.setdefault("OMP_NUM_THREADS","1")
    INCUMBENT, CANDIDATE = parameters(incumbent), parameters(candidate)
    sys.path.append(runtime)
    from browser_tensor import install
    install()
    from browser_checkpoint import load_model
    GRAPH = load_model(graph_bytes)


def bot(kind, seed, seat):
    rng=seed*4+seat
    if kind=="candidate": return LearnedPlanningBot(rng,seat,CANDIDATE)
    if kind=="incumbent": return LearnedPlanningBot(rng,seat,INCUMBENT)
    if kind=="frozen": return WeightedBot(rng,seat,PLANNING_WEIGHTS)
    if kind=="graph":
        from ppo_policy import PpoBot
        return PpoBot(GRAPH,rng,seat)
    raise ValueError("Unsupported policy " + kind)


def run_board(job):
    kind, seed, order, match = job
    lineup=("incumbent",)*3 if match=="mirror" else ORDERS[order]
    wins=unfinished=vp=0
    for own in range(4):
        opponents=iter(lineup)
        bots=[bot(kind if seat==own else next(opponents),seed,seat) for seat in range(4)]
        game,_=simulate(seed,bots=bots,resource_observers=True,limit=20_000)
        wins+=int(game.winner==own)
        unfinished+=int(game.winner is None)
        vp+=game.score(own,True)
    return kind,[seed,wins,4,unfinished,vp]


def panel(pool, boards, seed, match, path, report):
    partial_key="partial_"+match
    result=report.pop(partial_key,{"candidate":[],"incumbent":[]})
    observed={name:{r[0] for r in record} for name,record in result.items()}
    jobs=((model, seed+b, b%len(ORDERS),match) for b in range(boards) for model in result
          if seed+b not in observed[model])
    for index,(model,row) in enumerate(pool.map(run_board,jobs,chunksize=2),1):
        result[model].append(row)
        if index%96==0:
            save(path,{**report,partial_key:result})
            print(match, "compared board rows", sum(map(len,result.values())), "/", 2*boards,flush=True)
    for rows in result.values():
        rows.sort()
        if [r[0] for r in rows]!=list(range(seed,seed+boards)):
            raise ValueError("Board coverage mismatch")
    return {"panel_start":seed,"boards":boards,"summary":{k:scores(v) for k,v in result.items()},
            "paired":paired(result["candidate"],result["incumbent"]),"results":result}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--candidate",type=Path,required=True)
    p.add_argument("--incumbent",type=Path,required=True)
    p.add_argument("--incumbent-id",required=True)
    p.add_argument("--pages",type=Path,required=True,help="Pin and record the gh-pages revision before use")
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--boards",type=int,default=756)
    p.add_argument("--mirror-boards",type=int,default=256)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--smoke",action="store_true",help="Exercise both panels but forbid promotion")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if not a.smoke and (a.boards<756 or a.mirror_boards<256): p.error("Use >=756 strong and >=256 mirror boards")
    if a.seed<2110000 or a.boards>=10000 or a.mirror_boards>=10000: p.error("Use unused disjoint seed blocks")
    selected=json.loads(a.candidate.read_text())
    for seed_key, count_key in (("train_seed","train_boards"),("screen_seed","screen_boards")):
        if seed_key in selected and count_key in selected:
            start,count=selected[seed_key],selected[count_key]
            for other,n in ((a.seed,a.boards),(a.seed+10000,a.mirror_boards)):
                if max(start,other)<min(start+count,other+n):
                    p.error("Promotion boards overlap the candidate's selection boards")
    roster=json.loads((a.pages/"bots.json").read_text())
    graph=next(x for x in roster if x["id"]=="graph-imitation")
    graph_data=(a.pages/graph["path"]).read_bytes()
    incumbent,candidate=read_params(a.incumbent),read_params(a.candidate)
    pages_revision=subprocess.check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip()
    signature={"strong_seed":a.seed,"strong_boards":a.boards,"mirror_seed":a.seed+10000,
               "mirror_boards":a.mirror_boards,"pages_revision":pages_revision}
    report={"benchmark":"Strong mixed 1v3 and incumbent mirror","incumbent":a.incumbent_id,
        "signature":signature,
        "candidate_sha256":sha256(a.candidate.read_bytes()).hexdigest(),
        "incumbent_sha256":sha256(a.incumbent.read_bytes()).hexdigest(),
        "graph_sha256":sha256(graph_data).hexdigest(),"graph_runtime":"published NumPy inference",
        "strong_opponents":[a.incumbent_id,"graph-imitation","planning"],
        "orders":[list(x) for x in ORDERS],"order_rule":"board offset modulo 6; four focal seat rotations",
        "parameters":asdict(candidate),"smoke":a.smoke}
    if a.output.exists():
        saved=json.loads(a.output.read_text())
        if any(saved.get(k)!=v for k,v in report.items()):
            p.error("Existing validation state uses different inputs")
        if saved.get("decision"):
            print(saved["decision"]); return
        report=saved
    else:
        save(a.output,report)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=initialize,
                            initargs=(asdict(candidate),asdict(incumbent),str(a.pages/"runtime"),graph_data)) as pool:
        if "mirror" not in report:
            report["mirror"]=panel(pool,a.mirror_boards,a.seed+10000,"mirror",a.output,report)
            save(a.output,report)
        result=report["mirror"]
        print("Mirror guardrail:",result["paired"],flush=True)
        if not a.smoke and (result["paired"]["ci95"][0]<=-0.03 or any(r["unfinished"] for r in result["summary"].values())):
            report["decision"]="reject: incumbent mirror guardrail"
        else:
            report["strong"]=panel(pool,a.boards,a.seed,"strong",a.output,report)
            result=report["strong"]
            print("Strong panel:",result["paired"],flush=True)
            gains=result["paired"]
            report["decision"]="smoke only" if a.smoke else (
                "promote" if gains["gain"]>=0.02 and gains["ci95"][0]>0 and not any(r["unfinished"] for r in result["summary"].values())
                else "reject: no verified gain against the incumbent in strong mixed play")
    save(a.output,report)
    print(report["decision"],flush=True)

if __name__=="__main__":
    main()
