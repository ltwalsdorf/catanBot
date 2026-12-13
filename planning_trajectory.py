"""Schedule an ordinary policy from observed score trajectories, not hidden state."""
from math import isfinite
from planning_v2 import production
from planning_winning_offer import WinningOfferBot, policy as older, parameters, read_snake, read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer
from simulator import COSTS,covers
from resource_tracker import change

ARCH="planning-trajectory-v1"
MODES=("constant","snapshot","trajectory","tempo-only")


def read(c):
    if not isinstance(c,dict) or set(c)!={"mode","growth","dev","road","denial","scale"} or c["mode"] not in MODES:
        raise ValueError("Invalid trajectory profile")
    keys=("growth","dev","road","denial","scale")
    if any(type(c[k]) not in (int,float) or not isfinite(c[k]) or abs(c[k])>2 for k in keys) or not 0<=c["scale"]<=2:
        raise ValueError("Invalid adjustment coefficients")
    return c["mode"],*(c[k] for k in keys)


def clip(x,a=0.,b=1.):
    return max(a,min(b,x))


class ScoreHistory:
    def __init__(self):
        self.samples=[]

    def add(self,v):
        if v.phase not in ("roll","main") or v.offer is not None or v.seat!=v.turn%4:
            return
        if self.samples and self.samples[-1][0]>=v.turn:return
        self.samples=[(t,s) for t,s in self.samples if t>=v.turn-16]
        self.samples.append((v.turn,tuple(v.scores)))

    def tempo(self,v):
        old=next((s for t,s in self.samples if t<=v.turn-8),None)
        if old is None:return None
        return tuple((s-o)/max(2.,(v.turn-self.samples[0][0])/4.) for s,o in zip(v.scores,old))


def context(v,history,mode):
    s=v.seat
    rivals=[i for i in range(4) if i!=s]
    fastest=max(rivals,key=lambda r:(v.scores[r],-r))
    if mode=="constant":return .63,tuple(.55 if i==fastest else .18 for i in range(4))
    race=clip((max(v.scores[r] for r in rivals)-5)/4)
    gap=clip((v.scores[fastest]-v.scores[s]+1)/4)
    base=.44*race+.30*gap
    baseline=tuple(clip((v.scores[i]-4)/5) for i in range(4))
    if mode=="snapshot":return base,baseline
    speed=history.tempo(v)
    if speed is None:return base,baseline
    adv=max(speed[r] for r in rivals)-speed[s]
    pressure=clip(.45+1.18*adv)
    # Opponent momentum slightly discounts stale public score, while keeping
    # the largest observable scores urgent even if growth is briefly flat.
    threats=tuple(clip(.58*baseline[r]+.42*clip(.45+.8*(speed[r]-speed[s]))) for r in range(4))
    return (pressure if mode=="tempo-only" else clip(base+.50*pressure)),threats


class TrajectoryBot(WinningOfferBot):
    def __init__(self,*a,trajectory,**kw):
        super().__init__(*a,**kw)
        self.trajectory=trajectory
        self.history=ScoreHistory()
        self.local=None

    def choose(self,v):
        self.history.add(v)
        self.local=None
        self.last_trajectory_scores=0
        try:
            return super().choose(v)
        finally:
            self.local=None

    def score(self,v,a,road_lengths=None):
        val=super().score(v,a,road_lengths)
        mode,growth,dev,road,denial,scale=self.trajectory
        if (not scale or val>=100 or v.offer is not None or a.kind not in ("city","settlement","buy","road","robber")
                or v.phase not in ("main","robber") or v.scores[v.seat]>=9):
            return val
        if self.local is None:
            speed,threat=context(v,self.history,mode)
            rate=production(v.board,v.buildings,None)[v.seat]
            self.local=(speed,threat,rate)
        speed,threat,rate=self.local
        self.last_trajectory_scores+=1
        if a.kind=="buy":
            # Prefer scarce point routes under rising pressure, reserve
            # simultaneous construction receipts when the growth horizon is long.
            x=dev*(.68*speed-.40*(1-speed))
        elif a.kind in ("city","settlement"):
            # Ordinary permanent builds are already high-scoring; vary the
            # economy fit of alternative sites without overriding a win.
            from board import TOUCHES
            support=sum((6-abs(7-v.board.numbers[t]))*(.23-rate[v.board.resources[t]])
                        for t in TOUCHES[a.args[0]] if v.board.numbers[t])
            x=growth*(1.05-1.45*speed)*support/2
        elif a.kind=="road":
            h=change(v.hand,give=COSTS["road"])
            launch=covers(h,COSTS["settlement"])
            x=road*((.95-.70*speed) if launch else (.40-.88*speed))*max(.35,min(1.35,val+1.2))
        else:
            from board import TILES
            t,victim=a.args
            hottest=max((threat[b[0]] for i in TILES[t] if (b:=v.buildings[i]) and b[0]!=v.seat),default=0.)
            x=denial*(.65*hottest+.35*(threat[victim] if victim is not None else 0))
        return val+scale*x


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return TrajectoryBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),read_cards(c["cards"]),
        read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),read_premium(c["trade_premium"]),
        read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),offer=read_offer(c["winning_offer"]),
        trajectory=read(c["trajectory"]))
