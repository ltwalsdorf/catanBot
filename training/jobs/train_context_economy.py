"""Fit public position-dependent mixtures between two ordinary policy checkpoints."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import exp,log,sqrt
from pathlib import Path
from random import Random
from subprocess import check_output
from time import perf_counter

# The later optimizer does not alter the shared exact incumbent factory or
# the strict-veto match simulator. These helpers accept any published config.
from train_discard_horizon import describe
from planning_context_economy import ARCH,FIELDS,policy
from run import simulate
from simulator import Action
import validate_strong as standard
from planning_v2 import parameters
from train_planning_v2 import paired,save,scores

_INCUMBENT=None

def init(root, incumbent, graph):
    global _INCUMBENT
    _INCUMBENT=incumbent
    standard.initialize(incumbent["parameters"],incumbent["parameters"],root,graph)


class Conservative:
    """No acceptance, confirmation, or counter giving away a net card."""
    def __init__(self,bot):
        self.bot=bot

    def observe(self,view):
        if hasattr(self.bot,"observe"):
            self.bot.observe(view)

    def choose(self,view):
        a=self.bot.choose(view)
        o=view.offer
        if a.kind=="counter":
            return Action("reject") if sum(a.args[1])>sum(a.args[2]) else a
        if o is not None and a.kind in ("accept","confirm"):
            outgoing,incoming=(o.give,o.take) if o.maker==view.seat else (o.take,o.give)
            if sum(outgoing)>sum(incoming):
                return Action("reject" if a.kind=="accept" else "cancel")
        return a


def seats_for(config,seed,focal,lineup,conservative=False):
    others=iter(lineup)
    seats=[]
    for seat in range(4):
        if seat==focal:
            seats.append(policy(seed*4+seat,seat,config))
        else:
            k=next(others)
            rival=policy(seed*4+seat,seat,_INCUMBENT) if k=="incumbent" else standard.bot(k,seed,seat)
            seats.append(Conservative(rival) if conservative else rival)
    return seats


def play(job):
    name, config, seed, order, mode = job
    wins=inf=vp=0
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[order]
    for focal in range(4):
        seats=seats_for(config,seed,focal,lineup,mode=="conservative")
        g,_=simulate(seed,bots=seats,resource_observers=True)
        wins+=g.winner==focal
        inf+=g.winner is None
        vp+=g.score(focal,True)
    return name,[seed,wins,4,inf,vp]


def run(pool, configs, seed, boards, mode="strong", checkpoint=None, out=None, report=None):
    rows=report.pop(checkpoint,{name:[] for name,_ in configs}) if checkpoint else {name:[] for name,_ in configs}
    have={name:{r[0] for r in entries} for name,entries in rows.items()}
    jobs=((n,c,seed+i,i%6,mode) for i in range(boards) for n,c in configs if seed+i not in have[n])
    for j,(name,row) in enumerate(pool.map(play,jobs,chunksize=2),1):
        rows[name].append(row)
        if checkpoint and j%96==0:
            save(out,{**report,checkpoint:rows})
            print(mode,sum(map(len,rows.values())),"board rows of",boards*len(configs),flush=True)
    for x in rows.values():
        x.sort()
        if [r[0] for r in x]!=list(range(seed,seed+boards)): raise ValueError("Missing board rows")
    return rows


FITTING_SEED=650091
FRONTIER=3
ANCHORS=(
  (.8,1.25,.25,.0,.0),(1.25,.75,.4,.45,0.),(1.35,.4,1.25,0.,-.35),
  (.65,.50,1.25,.35,.0),(.25,1.5,.15,-.45,.45),
  (1.5,0.,0.,.0,.0),(.0,1.3,.4,.35,.15))

def revive(incumbent,warm,knobs):
    return {**incumbent,"architecture":ARCH,"context_economy":{"knobs":list(knobs),"warm":warm}}

def gen1(incumbent,warm):
    rng=Random(FITTING_SEED)
    configs=[]
    for n,x in enumerate(ANCHORS):
        configs.append((f"adaptive-{n:02}",revive(incumbent,warm,x)))
    for n in range(5):
        mix=(rng.uniform(.15,1.6),rng.uniform(.1,1.6),rng.uniform(.0,1.5),
             rng.uniform(-.65,.65),rng.uniform(-.65,.65))
        configs.append((f"adaptive-seeded-{n:02}",revive(incumbent,warm,[round(z,6) for z in mix])))
    configs.append(("ablation-static-eligible",revive(incumbent,warm,[1.,1.,1.,0.,0.])))
    configs.append(("ablation-previous-fixed",{**incumbent,"parameters":warm}))
    return configs

def gen2(incumbent,warm,frontier,controls):
    rng=Random(FITTING_SEED+1)
    models=list(frontier)+list(controls)
    a,b=[x["context_economy"]["knobs"] for _,x in frontier[:2]]
    blend=[round((u+v)/2,6) for u,v in zip(a,b)]
    models.append(("adaptive-crossover",revive(incumbent,warm,blend)))
    for n,(name,cfg) in enumerate(frontier):
        w=cfg["context_economy"]["knobs"]
        d=[rng.uniform(-.34,.34) for _ in w]
        models.append((f"adaptive-refine-{n}",revive(incumbent,warm,
                     [round(max(-1.2,min(1.9,a+b)),6) for a,b in zip(w,d)])))
    return models


def distance(cfg,incumbent):
    return sum(abs(z) for z in cfg.get("context_economy",{}).get("knobs",()))


def compare(finalists,panels,incumbent):
    mixed,strict=panels
    res={}
    for name,cfg in finalists:
        ordinary=paired(mixed[name],mixed["incumbent"])
        safe=paired(strict[name],strict["incumbent"])
        spread=distance(cfg,incumbent)
        viable=(safe["gain"]>=-.035 and not any(scores(r)["unfinished"] for r in (mixed[name],strict[name])))
        # Use paired actual wins, with conservative floor and a mild L1 trust penalty.
        fitness=.72*ordinary["gain"]+.28*safe["gain"]-.0012*spread
        res[name]={"mixed":ordinary,"strict":safe,"distance":spread,"fitness":fitness,"eligible":viable}
    return res


def ordered(rows,comparison):
    return sorted(rows,key=lambda p:(comparison[p[0]]["eligible"],comparison[p[0]]["fitness"],p[0]),reverse=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    start=perf_counter()
    catalog={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    ident="planning-winning-offer-55"
    cfgpath=a.pages/catalog[ident]["path"]
    incumbent=json.loads(cfgpath.read_text())
    assert incumbent["architecture"]=="planning-winning-offer-v1"
    graph=(a.pages/catalog["graph-imitation"]["path"]).read_bytes()
    warm_source=(Path(__file__).resolve().parents[2] / 'experiments')/"challengers/064/challenger-64-joint-evolution.json"
    warm=json.loads(warm_source.read_text())["candidate"]["parameters"]
    parameters(warm)
    base=9005000 if a.smoke else 8471000
    panels={"fit1_mixed":(base,6 if a.smoke else 24,"strong"),
            "fit1_strict":(base+3000,6 if a.smoke else 24,"conservative"),
            "fit2_mixed":(base+1000,6 if a.smoke else 42,"strong"),
            "fit2_strict":(base+4000,6 if a.smoke else 36,"conservative"),
            "screen":(base+10000,6 if a.smoke else 108,"strong"),
            "conservative":(base+6000,6 if a.smoke else 108,"conservative"),
            "mirror":(base+30000,6 if a.smoke else 256,"mirror"),
            "strong":(base+20000,6 if a.smoke else 756,"strong")}
    panel_meta={k:{"seed":v[0],"boards":v[1],"mode":v[2]} for k,v in panels.items()}
    meta={"experiment":"two-stage paired fitting for setup and in-game adaptive ordinary economy weights",
          "incumbent":ident,"incumbent_architecture":incumbent["architecture"],"incumbent_config":incumbent,
          "incumbent_config_sha256":sha256(cfgpath.read_bytes()).hexdigest(),
          "simulator_sha256":sha256((Path(__file__).resolve().parents[2] / 'simulator.py').read_bytes()).hexdigest(),
          "graph_sha256":sha256(graph).hexdigest(),
          "pages_revision":check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip(),
          "ruleset":"classic-knight-preroll-v1","strong_opponents":[ident,"graph-imitation","planning"],
          "rules":{"panels":panel_meta,"optimizer_seed":FITTING_SEED,"fields":list(FIELDS),"warm_source_sha256":sha256(warm_source.read_bytes()).hexdigest(),
                   "focal_seats":4,"opponent_order":"board offset modulo 6",
                   "normal_dice_on_all_panels":True,"strict_training_minimum_gain":-.035,
                   "fitting_win_weights":{"mixed":.72,"strict":.28},"fitting_distance_penalty":.0012,
                   "strict_opponents":"reject or cancel giving away a net card",
                   "screen_minimum_gain":.015,"primary_minimum_gain":.02,"primary_lower_ci_minimum":0,
                   "mirror_lower_ci_minimum":-.03},
          "smoke":a.smoke}
    report=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    if any(report.get(k)!=v for k,v in meta.items()):raise RuntimeError("Mismatched experiment inputs")
    if report.get("decision"):
        print(report["decision"]);return
    save(a.output,report)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
         initargs=(str(a.pages/"runtime"),incumbent,graph)) as pool:
        def sample(k,models):
            raw=k+"_boards_raw"
            if raw not in report:
                seed,boards,mode=panels[k]
                panel=run(pool,models,seed,boards,mode,k+"_rows",a.output,report)
                report[raw]=panel
                report[k]={n:scores(rows) for n,rows in panel.items()}
                save(a.output,report)
                print("Finished panel",k,len(models),boards,{n:x["wins"] for n,x in report[k].items()},flush=True)
            return report[raw]
        pop=gen1(incumbent,warm)
        ref=[("incumbent",incumbent)]
        report["generation1_configs"]=dict(pop)
        first=[sample(k,pop+ref) for k in ("fit1_mixed","fit1_strict")]
        measure=compare(pop,first,incumbent)
        order=ordered(pop,measure)
        controls=[x for x in order if x[0].startswith("ablation-")]
        frontier=[x for x in order if not x[0].startswith("ablation-")][:FRONTIER]
        report.update(generation1_rank=measure,frontier=[n for n,_ in frontier],ablations=[n for n,_ in controls])
        after=gen2(incumbent,warm,frontier,controls)
        report["generation2_configs"]=dict(after)
        second=[sample(k,after+ref) for k in ("fit2_mixed","fit2_strict")]
        c2=compare(after,second,incumbent)
        report["generation2_rank"]=c2
        n,candidate=ordered([x for x in after if not x[0].startswith("ablation-")],c2)[0]
        report.update(selected=n,candidate=candidate,parameters=candidate["parameters"],
                      gate=dict(zip(FIELDS,candidate["context_economy"]["knobs"])))
        save(a.output,report)
        if not c2[n]["eligible"] and not a.smoke:
            report["decision"]="reject: no finalist satisfied the conservative fitting floor"
        else:
            screen=sample("screen",[(n,candidate),*ref])
            report["screen_paired"]=paired(screen[n],screen["incumbent"])
            print("Screen",n,report["screen_paired"],flush=True)
            save(a.output,report)
            finalists=[("candidate",candidate),*ref]
            def confirm(k):
                rows=sample(k,finalists)
                seed,boards,_=panels[k]
                report[k]=describe(rows,seed,boards)
                save(a.output,report)
                return report[k]
            confirm("conservative")
            screen_pass=report["screen_paired"]["gain"]>=.015 and not any(x["unfinished"] for x in report["screen"].values())
            if not a.smoke and not screen_pass:
                report["decision"]="reject: context economy missed the champion-based screening threshold"
            else:
                mirror=confirm("mirror")
                if not a.smoke and (mirror["paired"]["ci95"][0]<=-.03 or any(x["unfinished"] for x in mirror["summary"].values())):
                    report["decision"]="reject: incumbent mirror guardrail"
                else:
                    strong=confirm("strong")
                    gate=strong["paired"]
                    good=gate["gain"]>=.02 and gate["ci95"][0]>0 and not any(x["unfinished"] for x in strong["summary"].values())
                    report["decision"]="smoke only" if a.smoke else ("promote" if good else "reject: no verified win-rate improvement on strong validation")
    report["wall_seconds_last_invocation"]=round(perf_counter()-start,2)
    save(a.output,report)
    print(report["decision"],flush=True)

if __name__=="__main__":
    main()
