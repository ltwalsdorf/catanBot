"""Learn where an early, exactly cost-matched bank redirect helps a paid city."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
from random import Random
from statistics import mean
from subprocess import check_output

from audit_loss_paths import sites
from audit_premium_receipts import init
from diagnose_dice_variance import dice
from fit_dense_value import CONTROL, PIN
from run import Simulation
from simulator import COSTS
from survey_midgame_branches import snapshot
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard

SEED=24147000
BOARDS=96
FIT=60
ARMS=("all","no_settlement_loss","closes_city","no_settlement_loss_close")
MASKS=(0x51428CA7,0x9D113E42)


def shortage(hand,kind):
    return tuple(max(0,z-x) for x,z in zip(hand,COSTS[kind]))


def only_missing(hand,kind):
    x=shortage(hand,kind)
    return next((i for i,q in enumerate(x) if q==1),None) if sum(x)==1 else None


def bank_hand(g,v,a):
    give,take=a.args
    h=list(v.hand)
    h[give]-=g.rate(v.seat,give)
    h[take]+=1
    assert min(h)>=0
    return tuple(h)


def option(g,v,a,score):
    """Same card out, rate and hand size; compare the change in legal city deficit."""
    if a.kind!="bank" or not sites(g,v.seat)[1]:
        return None
    h=bank_hand(g,v,a)
    prior=sum(shortage(h,"city"))
    if prior not in (1,2):return None
    choices=[]
    can_settle=bool(sites(g,v.seat)[0])
    for b in v.actions:
        if b.kind!="bank" or b==a or b.args[0]!=a.args[0] or b.args[1] not in (3,4):
            continue
        alt=bank_hand(g,v,b)
        deficit=sum(shortage(alt,"city"))
        if deficit>=prior:continue
        ds=(sum(shortage(alt,"settlement"))-sum(shortage(h,"settlement"))) if can_settle else 0
        choices.append((b,prior,deficit,ds))
    return max(choices,key=lambda x:(score(x[0]),-x[0].args[1]),default=None)


def sampler_error(bot,exc):
    return exc.args==(19,) and type(getattr(bot,"bot",bot)).__name__=="PpoBot"


def branch(origin,a,tape,p):
    s=snapshot(origin)
    g=s.game
    g.dice=iter(tuple(islice(dice(tape),2000)))
    until=g.turn+8
    start=len(g.events)
    g.validate(a);s.advance(a)
    near=None
    for _ in range(20000):
        if near is None and (g.turn>=until or g.winner is not None):
            paid=Counter(e.data[1] for e in g.events[start:] if e.kind=="build" and
                         e.data[0]==p and any(e.data[3]))
            near=dict(city=paid["city"],settlement=paid["settlement"],road=paid["road"],
                      vp=g.score(p,True),window_ended_with_game=g.winner is not None)
        if g.winner is not None:
            return dict(won=int(g.winner==p),winner=g.winner,near=near)
        b,v=s.decision()
        try:
            move=b.choose(v)
        except KeyError as ex:
            if not sampler_error(b,ex):raise
            return dict(censored="graph_padded_index_19",at=g.turn,phase=g.phase,seat=v.seat)
        s.advance(move)
    raise RuntimeError("unfinished branch")


def play(job):
    i,p,strict=job
    seed=SEED+i
    s=Simulation(seed,core.seats_for(core._INCUMBENT,seed,p,standard.ORDERS[i%6],strict),resource_observers=True)
    g=s.game
    c=Counter()
    evidence=[]
    pick=None
    rng=Random(seed*4+p+0x303131)
    paid=set()
    for _ in range(20000):
        if g.winner is not None or g.turn>=24:break
        b,v=s.decision()
        ours=(v.seat==p and v.phase=="main" and v.offer is None and max(v.scores)<9)
        pending=ours and bool(b.cert_queue and b.cert_turn==v.turn and b.cert_queue[0] in v.actions)
        try:
            a=b.choose(v)
        except KeyError as exc:
            if not sampler_error(b,exc):raise
            return dict(seed=seed,seat=p,order=i%6,censored="graph_padded_index_19",
                        at=g.turn,phase=g.phase,actor=v.seat)
        if ours and not pending and not b.last_certificate and not b.last_winning_quote:
            n=sites(g,p)
            if a.kind=="end" and g.turn not in paid:
                for j,k in enumerate(("settlement","city")):
                    need=only_missing(v.hand,k)
                    if n[j] and need is not None:
                        one_bank=any(sum(shortage(bank_hand(g,v,x),k))==0 for x in v.actions if x.kind=="bank")
                        evidence.append([g.turn,k,need,one_bank])
            if a.kind=="bank":
                c["eligible_bank"]+=1
                m=option(g,v,a,lambda x:b.score(v,x))
                if m:
                    alt,prior,deficit,settle=m
                    c["matched_menu"]+=1
                    # Uniform within exposed source-game menus, regardless of any outcomes.
                    if rng.randrange(c["matched_menu"])==0:
                        g.validate(alt)
                        ctx=dict(turn=v.turn,hand=v.hand,scores=v.scores,public_gap=g.score(p)-
                            max(g.score(q) for q in range(4) if q!=p),city_sites=n[1],settlement_sites=n[0],
                            city_before=sum(shortage(v.hand,"city")),base_deficit=prior,alt_deficit=deficit,
                            settlement_deficit_change=settle,rate=g.rate(p,a.args[0]),city_card=alt.args[1],
                            base=[a.kind,a.args],alt=[alt.kind,alt.args])
                        pick=(snapshot(s),a,alt,ctx)
        start=len(g.events)
        s.advance(a)
        if any(e.kind=="build" and e.data[0]==p and e.data[1] in ("city","settlement") and any(e.data[3])
               for e in g.events[start:]):
            paid.add(g.turn)
    else:raise RuntimeError("source failed to reach six laps")
    r=dict(seed=seed,seat=p,order=i%6,counts=c,source_shortfalls=evidence)
    if pick:
        origin,a,alt,m=pick
        m["tapes"]=[]
        for mask in MASKS:
            tape=(seed*4+p)^mask
            m["tapes"].append([tape,branch(origin,a,tape,p),branch(origin,alt,tape,p)])
        r["case"]=m
    return r


def match(case,arm):
    return (("no_settlement_loss" not in arm or case["settlement_deficit_change"]<=0)
            and ("close" not in arm or case["alt_deficit"]==0))


def describe(rows,arm):
    used=[r for r in rows if "case" in r and match(r["case"],arm)]
    buckets=defaultdict(list)
    c=Counter()
    for r in used:
        for _,base,alt in r["case"]["tapes"]:
            if "censored" in base or "censored" in alt:
                c["censored_pairs"]+=1
                continue
            c["pairs"]+=1
            diff={k:alt["near"][k]-base["near"][k] for k in ("city","settlement","road","vp")}
            win=alt["won"]-base["won"]
            c.update({"delta_"+k:v for k,v in diff.items()})
            c.update({"base_wins":base["won"],"alt_wins":alt["won"]})
            buckets[r["seed"]].append((diff["city"],diff["city"]+diff["settlement"],win))
    by_board=[tuple(mean(v) for v in zip(*b)) for b in buckets.values()]
    mean_gain=tuple(mean(v) for v in zip(*by_board)) if by_board else None
    ci=None
    if len(by_board)>=2:
        rng=Random(222)
        seq=[p[2] for p in by_board]
        vals=sorted(mean(rng.choices(seq,k=len(seq))) for _ in range(2000))
        ci=[vals[50],vals[1949]]
    return dict(cases=len(used),boards=len(by_board),net=c,board_mean_city_structure_win=mean_gain,
                paired_win_ci95=ci)


def fit(raw):
    def subset(is_training):
        return {k:[r for r in rows if (r["seed"]<SEED+FIT)==is_training] for k,rows in raw.items()}
    def evaluate(part):
        return {regime:{arm:describe(rows,arm) for arm in ARMS} for regime,rows in part.items()}
    tr=evaluate(subset(True))
    def risk_ok(arm):
        vals=[x[arm] for x in tr.values()]
        return all(v["boards"]>=8 and v["net"].get("censored_pairs",0)==0 and
                   v["board_mean_city_structure_win"][0]>0 and v["board_mean_city_structure_win"][1]>=0 and
                   v["board_mean_city_structure_win"][2]>=-.025 for v in vals)
    qualified=[arm for arm in ARMS if risk_ok(arm)]
    best=max(qualified,key=lambda a:(min(x[a]["board_mean_city_structure_win"][0] for x in tr.values()),a),
             default=None)
    held=evaluate(subset(False))
    return tr,best,held


def coverage(rows):
    cases=[r["case"] for r in rows if "case" in r]
    return dict(games=len(rows),censored=sum("censored" in r for r in rows),
        eligible_bank=sum(r.get("counts",{}).get("eligible_bank",0) for r in rows),
        menus=sum(r.get("counts",{}).get("matched_menu",0) for r in rows),
        cases=len(cases),tied_or_ahead=sum(c["public_gap"]>=0 for c in cases),
        immediately_funded_city=sum(c["alt_deficit"]==0 for c in cases),
        shortfalls=dict(Counter(f"{x[1]}:{x[2]}" for r in rows
                               for x in r.get("source_shortfalls",[]) if not x[3])))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for a in ("pages","raw","output"):p.add_argument("--"+a,type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    champion=a.pages/"models"/(CONTROL+".json")
    cfg=json.loads(champion.read_text())
    assert sha256(champion.read_bytes()).hexdigest()==PIN
    roster={m["id"]:m for m in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    raw={}
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),cfg,graph)) as pool:
        for k,strict in (("ordinary",False),("conservative",True)):
            raw[k]=list(pool.map(play,((i,s,strict) for i in range(BOARDS) for s in range(4)),chunksize=2))
            print(k,len(raw[k]),sum("case" in r for r in raw[k]),flush=True)
    with a.raw.open("wb") as f, gzip.GzipFile(fileobj=f,mode="wb",mtime=0,filename="") as z:
        z.write((json.dumps(raw,sort_keys=True,separators=(",",":"))+"\n").encode())
    tr,best,held=fit(raw)
    report=dict(experiment=222,diagnostic_only=True,ruleset="classic-knight-preroll-v1",
        incumbent=CONTROL,incumbent_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),
        revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        seed=SEED,boards=BOARDS,fit_boards=FIT,
        design="Champion prefixes with natural dice and balanced opposing order. During first six focal turns reservoir-sample one menu per seat-game. Override a voluntary bank trade only with an exact, legal same-payment bank trade taking ore/grain and reducing a currently accessible city's post-trade shortage from one or two missing cards. Fork snapshot after champion decision, preserve proof queue and winning quotes, apply one legal move then resume identical frozen agents. Two matched diagnostic dice tapes through full game; early purchases measured through two focal turns. Cohort selection uses eight independent boards per market, no sampler censor, city gain, nonnegative combined paid structure effect, and win gain >= -2.5pp on fit only. Held never alters selection. No playable policy or formal panel was tested.",
        source={k:coverage(v) for k,v in raw.items()},fit=tr,selected=best,held=held,
        decision=("No release: no subgroup cleared the fit gate in both markets." if best is None
                  else "No release; paired intervention diagnostic only."),
        limitations="The same-payment bank subset does not test all ways to preserve ore or grain. The tiny held groups are descriptive, with percentile bootstrap potentially degenerate when no pair changed winners.",
        raw=dict(path=str(a.raw),sha256=sha256(a.raw.read_bytes()).hexdigest()))
    save(a.output,report)
    print(best,flush=True)

if __name__=="__main__":main()
