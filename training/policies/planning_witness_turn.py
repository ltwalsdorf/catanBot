"""Honor a paid economic witness only when its public state still matches."""
from math import isfinite
from planning_certified_finish import advance,initial,score,steps
from planning_economy_beam import alternatives,value
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-witness-turn-v1"
PAID=("city","settlement","road","bank")


def witnesses(v,root,firsts,width=4):
    """Best reachable legal prefix, with shortest equal-valued path."""
    p=v.seat
    result={}
    for a,gap in firsts:
        after=root if a.kind=="end" else advance(root,p,v.board,a)
        best=(value(v,after),((root,a),),after)
        layer=[(after,best[1])]
        visited={after}
        for _ in range(2 if a.kind!="end" else 0):
            children=[]
            for node,path in layer:
                if score(node,p)>=10:continue
                for b in steps(node,p,v.board,bank=True):
                    future=advance(node,p,v.board,b)
                    if future in visited:continue
                    visited.add(future)
                    gain=value(v,future)
                    witness=(*path,(node,b))
                    if gain>best[0]:best=(gain,witness,future)
                    children.append((gain,future,witness))
            layer=[(future,path) for _,future,path in sorted(children,key=lambda z:z[0],reverse=True)[:width]]
            if not layer:break
        result[a]=(*best,gap,after)
    return result


def proposal(v,items,floor):
    root=initial(v);original=items[0][0]
    options=witnesses(v,root,items)
    baseline=options[original][0]
    best,rank=None,floor
    for a,(merit,plan,goal,gap,first) in options.items():
        if a==original or a.kind not in PAID or len(plan)<2 or score(goal,v.seat)<=score(first,v.seat):
            continue
        lift=gap+.55*(merit-baseline)
        if lift>rank:
            best=(a,plan,goal,lift);rank=lift
    return best


def safe_follow(v,anchor,queue,turn,protected):
    if (protected or not queue or turn!=v.turn or v.phase!="main" or v.offer is not None
            or anchor.kind not in (*PAID,"end")):
        return None
    state,action=queue[0]
    return action if action.kind in PAID and action in v.actions and initial(v)==state else None


def read(c):
    if not isinstance(c,dict) or set(c)!={"mode","floor"}:
        raise ValueError("Invalid witness settings")
    m,f=c["mode"],c["floor"]
    if m not in ("commit","greedy") or type(f) not in (float,int) or not isfinite(f) or not 0<=f<=1:
        raise ValueError("Invalid witness settings")
    return m,f


class WitnessBot(WinningOfferBot):
    def __init__(self,*args,offer,witness,collect=False):
        super().__init__(*args,offer=offer)
        self.witness=witness
        self.collect=collect
        self.pending=()
        self.witness_turn=-1
        self.witness_info=None
        self.followed=False
        self.cancelled=False

    def choose(self,v):
        self.witness_info=None;self.followed=False;self.cancelled=False
        lock=bool(self.cert_queue)
        a=super().choose(v)
        protected=bool(lock or self.last_certificate or self.last_winning_quote)
        mode,floor=self.witness
        if self.pending:
            b=safe_follow(v,a,self.pending,self.witness_turn,protected)
            if b is not None:
                self.pending=self.pending[1:];self.followed=True
                return b
            self.pending=();self.cancelled=True
        if self.witness_turn==v.turn or protected:return a
        options=alternatives(self,v,a,lock)
        if not options:return a
        found=proposal(v,options,floor)
        if not found:return a
        b,plan,goal,margin=found
        self.witness_info=(a,b,plan,goal,margin)
        if self.collect:return a
        self.witness_turn=v.turn
        if mode=="commit":self.pending=plan[1:]
        return b


def make(seed,seat,c,collect=False):
    return WitnessBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),witness=read(c["witness_turn"]),collect=collect)


def policy(seed,seat,c):
    return make(seed,seat,c) if c.get("architecture")==ARCH else older(seed,seat,c)
