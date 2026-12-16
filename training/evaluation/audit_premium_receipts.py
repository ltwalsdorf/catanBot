"""Trace one-for-two and one-for-three premiums to real transfers and use."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import gzip
import json
from pathlib import Path
from subprocess import check_output

from fit_dense_value import CONTROL,PIN
from run import Simulation
from simulator import Action,COSTS,covers
from planning_counteroffer import possible_builds
from planning_winning_offer import policy
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard

PANELS={"ordinary":(23747000,36,False),"conservative":(23751000,36,True)}
STEPS=frozenset(("offer","counter","accept","reject","cancel","confirm"))
POINTS=frozenset(("city","settlement"))

def init(root,c,graph):
    core.policy=policy
    core.init(root,c,graph)

def terms(offer,p):
    if p==offer.maker:return offer.give,offer.take
    if p==offer.target:return offer.take,offer.give
    return None

def sizes(offer,p):
    x=terms(offer,p)
    return tuple(map(sum,x)) if x else None

def status(paid,decision):
    if decision=="accept":
        assert paid
        return "accepted"
    return ("affordable_" if paid else "unaffordable_")+decision

def is_premium(n):
    return n is not None and n[0]==1 and n[1] in (2,3)

class Census:
    def __init__(self,seat):
        self.seat=seat
        self.counts=Counter()
        self.quotes=[]
        self.receipts=[]
        self.live=None
        self.pending=None
        self.future=[]
        self.source=None
        self.depth=0

    def begin(self,g,a,v):
        # Capture only *legality* from the simulation. This is an offline label,
        # not a runtime player input. Policy has already made its decision.
        self.pending=(g.offer,g.actor,g.active,g.turn,
            Action("accept") in v.actions if g.offer and not g.accepted else None,
            tuple(g.players[self.seat].cards))
        if a.kind in ("counter","reject","accept","cancel","confirm") and self.live and g.offer==self.live[0]:
            _,line=self.live
            if a.kind in ("counter","reject","accept"):
                line["response"]=status(self.pending[4],a.kind)
            if a.kind in ("cancel","confirm"):
                line["confirmer"]=g.actor
                assert g.actor==g.active

    def after(self,g,a,v,events):
        old,actor,active,turn,pay,hand=self.pending
        p=self.seat
        assert all(e.viewers is None for e in events)
        for e in events:
            if e.kind in ("offer","counter"):
                if self.live:
                    # A nested counter is a new quote, never a success of
                    # the older exact terms, even when its size is unchanged.
                    self.live[1]["terminal"]="superseded"
                    self.live=None
                q=e.data[0]
                self.source=e.kind
                self.depth=0 if e.kind=="offer" else self.depth+1
                if q.maker==p:
                    n=sizes(q,p)
                    self.counts[f"focal_{e.kind}s"]+=1
                    if is_premium(n):
                        line=dict(turn=turn,source=e.kind,maker=q.maker,target=q.target,active=active,
                            give=q.give,take=q.take,price=n[1],off_turn=p!=active,depth=self.depth,
                            terminal=None,response=None,confirmer=None,
                            original_affordable=pay,original_net=None if old is None else
                                (sum(terms(old,p)[1])-sum(terms(old,p)[0]) if terms(old,p) else None))
                        if e.kind=="counter" and old is not None:
                            line["original"]=[old.maker,old.target,old.give,old.take]
                        self.quotes.append(line);self.live=(q,line)
            elif e.kind=="reject" and self.live and actor==self.live[0].target:
                q,line=self.live
                line["terminal"]="rejected"
                self.live=None
                # A broadcast retarget can produce a new valid response on
                # identical terms; attach a new segment to that recipient.
                if g.offer is not None and g.offer!=q:
                    assert (g.offer.maker,g.offer.give,g.offer.take)==(q.maker,q.give,q.take)
                    line=dict(line,target=g.offer.target,response=None,terminal=None,confirmer=None)
                    self.quotes.append(line);self.live=(g.offer,line)
            elif e.kind=="cancel":
                if self.live:
                    self.live[1]["terminal"]="canceled"
                    self.live=None
            elif e.kind=="trade":
                q=e.data[0]
                n=sizes(q,p)
                assert q==old and active==actor
                if self.live:
                    assert q==self.live[0] and self.live[1]["response"]=="accepted"
                    self.live[1]["terminal"]="confirmed"
                    self.live=None
                if n is not None:
                    self.counts["confirmed_focal_trades"]+=1
                    self.counts["net_cards_all_confirmed"]+=n[1]-n[0]
                    if n[1]>n[0]:
                        self.counts["off_turn_positive_transfers" if active!=p else "active_positive_transfers"]+=1
                    if is_premium(n):
                        bought=tuple(g.players[p].cards)
                        h0,h1=terms(q,p)
                        assert bought==tuple(x-y+z for x,y,z in zip(hand,h0,h1))
                        after=g.view(seat=p)
                        goals=possible_builds(after,p)
                        line=dict(turn=turn,active=active,confirmer=actor,beneficiary=p,
                            maker=q.maker,target=q.target,give=q.give,take=q.take,net=n[1]-n[0],price=n[1],
                            off_turn=active!=p,source=self.source,depth=self.depth,
                            new_funded=[k for k in goals if covers(bought,COSTS[k]) and not covers(hand,COSTS[k])],
                            new_over_seven=sum(hand)<=7<sum(bought),post_size=sum(bought),followup=[],followup_complete=False)
                        self.receipts.append(line)
                        self.future.append((turn+(p-active)%4,line))
            elif e.kind=="discard" and e.data[0]==p:
                for end,line in self.future:
                    if turn<=end:line["followup"].append([turn,"discard_before_spend"])
            elif e.kind=="build" and e.data[0]==p and e.data[1] in POINTS:
                for end,line in self.future:
                    if turn==end:line["followup"].append([turn,e.data[1]])
        for end,line in self.future:
            if g.turn>end or g.winner is not None:
                line["followup_complete"]=g.turn>end or (g.winner==p and g.turn==end)
                line["followup_end_turn"]=g.turn
        self.future=[(t,l) for t,l in self.future if g.turn<=t and g.winner is None]

    def complete(self):
        assert self.live is None and all(r["terminal"] for r in self.quotes)
        return {"counts":dict(self.counts),"quotes":self.quotes,"receipts":self.receipts}

def step(sim,collector,a,v):
    collector.begin(sim.game,a,v)
    start=len(sim.game.events);sim.advance(a)
    collector.after(sim.game,a,v,tuple(e for e in sim.game.events[start:] if e.viewers is None))

def run(job):
    i,seed,p,strict=job
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,p,standard.ORDERS[i%6],strict),resource_observers=True)
    g=sim.game;c=Census(p)
    for _ in range(20000):
        if g.winner is not None:break
        b,v=sim.decision()
        step(sim,c,b.choose(v),v)
    else:raise RuntimeError("Unfinished source game")
    return {"seed":seed,"seat":p,"order":i%6,"winner":g.winner,**c.complete()}

def summarize(rows):
    gross=Counter();groups={};transfers={};board_support={}
    off_turn=[]
    for row in rows:
        gross.update(row["counts"])
        for q in row["quotes"]:
            key=f'{q["source"]}:one_for_{q["price"]}'
            c=groups.setdefault(key,Counter())
            c["quotes"]+=1
            c[q["response"] or "no_reply"]+=1
            c["terminal:"+q["terminal"]]+=1
            if q["source"]=="counter":
                c["original_payable"]+=bool(q["original_affordable"])
                c["original_even"]+=q["original_net"]==0
            if q["terminal"]=="confirmed":board_support.setdefault(key,set()).add(row["seed"])
        for r in row["receipts"]:
            key=f'{"off_turn" if r["off_turn"] else "active"}:{r["source"]}:one_for_{r["price"]}'
            c=transfers.setdefault(key,Counter())
            c["receipts"]+=1;c["net_cards"]+=r["net"]
            c["funded_point_recipe"]+=bool(r["new_funded"]);c["crossed_seven"]+=r["new_over_seven"]
            c["followup_complete"]+=r["followup_complete"]
            c["later_point_build"]+=any(k in POINTS for _,k in r["followup"])
            c["discard_before_spending"]+=any(k=="discard_before_spend" for _,k in r["followup"])
        if any(r["off_turn"] and r["source"]=="counter" and r["maker"]==row["seat"] for r in row["receipts"]):
            off_turn.append(row["seed"])
    return dict(games=len(rows),gross=dict(gross),quotes=groups,confirmed_boards={k:len(v) for k,v in board_support.items()},
        transfers=transfers,games_with_focal_off_turn_premium_counter_receipt=len(off_turn),
        boards_with_focal_off_turn_premium_counter_receipt=len(set(off_turn)))

def by_counterparty(rows):
    result={}
    for row in rows:
        seats=dict(zip((p for p in range(4) if p!=row["seat"]),standard.ORDERS[row["order"]]))
        for q in row["quotes"]:
            if q["source"]!="counter":continue
            c=result.setdefault(seats[q["target"]],{}).setdefault(str(q["price"]),Counter())
            c["issued"]+=1
            c["confirmed"]+=q["terminal"]=="confirmed"
            c["unable"]+=(q["response"] or "").startswith("unaffordable")
            c["affordable_decline"]+=q["response"] in ("affordable_reject","affordable_counter")
    return result


def main():
    p=ArgumentParser(description=__doc__)
    for n in ("pages","output","raw"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--workers",type=int,default=7);a=p.parse_args()
    model=a.pages/"models"/(CONTROL+".json")
    assert sha256(model.read_bytes()).hexdigest()==PIN
    cfg=json.loads(model.read_text())
    cat={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    r=dict(experiment=218,diagnostic_only=True,incumbent=CONTROL,incumbent_sha256=PIN,
        graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",opponents=[CONTROL,"graph-imitation","planning"],panels=PANELS)
    raw={}
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),cfg,graph)) as pool:
        for k,(lo,n,strict) in PANELS.items():
            raw[k]=list(pool.map(run,[(i,lo+i,f,strict) for i in range(n) for f in range(4)],chunksize=2))
            print(k,summarize(raw[k]),flush=True)
    r["results"]={k:summarize(rows) for k,rows in raw.items()}
    r["counterparty_census"]={k:by_counterparty(rows) for k,rows in raw.items()}
    r["design"]="Whole-game census of actual focal premium quotes and receipts, with further coarsened post-transfer funds for a point recipe and next own build. Verify separately real accepted+confirmed and accepted+canceled fixtures. Exact received bundle is from the trade event, off-turn status from the beneficiary rather than the confirmer. Affordability is a simulator legality label, never an input to a playing policy."
    r["future_price_support"]=all(r["results"]["ordinary"]["confirmed_boards"].get(f"counter:one_for_{p}",0)>=8 for p in (2,3))
    r["decision"]="price-comparison support floor met on ordinary boards" if r["future_price_support"] else "insufficient two- and three-card completed counter support for a new price policy"
    with a.raw.open("wb") as f:
        with gzip.GzipFile(fileobj=f,filename="",mtime=0,mode="wb") as z:
            z.write((json.dumps(raw,sort_keys=True,separators=(",",":"))+"\n").encode())
    r["raw"]={"path":str(a.raw),"sha256":sha256(a.raw.read_bytes()).hexdigest()}
    save(a.output,r)

if __name__=="__main__":main()
