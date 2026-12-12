"""Exact released opponent substitutions for reproducible Catan league fitting."""
from itertools import permutations
from planning_winning_offer import policy
from run import simulate
from train_discard_horizon import init as initialize, play as normal_play
import validate_strong as standard

IDS={"premium":"planning-trade-premium-31","defense":"planning-trade-defense-36",
     "offer":"planning-winning-offer-55"}
KINDS={"premium":"planning-trade-premium-v1","defense":"planning-trade-defense-v1",
       "offer":"planning-winning-offer-v1"}
_LEAGUE={}
_INCUMBENT=None

def init(root,incumbent,graph,league):
    global _INCUMBENT,_LEAGUE
    assert set(league)==set(IDS)
    assert all(league[k]["architecture"]==a for k,a in KINDS.items())
    _INCUMBENT,_LEAGUE=incumbent,league
    initialize(root,incumbent,graph)

def order_of(mode,order):
    return tuple(permutations(("incumbent","graph",mode)))[order]

def league_seats(candidate, seed, focal, lineup):
    ordered=iter(lineup)
    out=[]
    for seat in range(4):
        s=seed*4+seat
        if seat==focal:
            out.append(policy(s,seat,candidate));continue
        arm=next(ordered)
        if arm=="incumbent":out.append(policy(s,seat,_INCUMBENT))
        elif arm in _LEAGUE:out.append(policy(s,seat,_LEAGUE[arm]))
        else:out.append(standard.bot(arm,seed,seat))
    return out

def play(job):
    name,cfg,seed,order,mode=job
    if mode not in IDS:return normal_play(job)
    lineup=order_of(mode,order)
    wins=unfinished=vp=0
    for focal in range(4):
        g,_=simulate(seed,bots=league_seats(cfg,seed,focal,lineup),resource_observers=True)
        wins+=g.winner==focal
        unfinished+=g.winner is None
        vp+=g.score(focal,True)
    return name,[seed,wins,4,unfinished,vp]
