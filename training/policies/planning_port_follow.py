"""Follow a useful first-road port plan only while near completion."""
from collections import deque
from board import EDGES,INCIDENT,TOUCHES,settlement_site_open
from planning_first_port_road import FirstPortRoadBot, first_road, options, settings as read_first
from planning_winning_offer import (policy as older, parameters, read_snake,read_cards,read_counter,
                                   read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,bank_rate,covers
from weighted_bot import build_deficit

ARCH="planning-port-follow-v1"
FULL=tuple(x+y for x,y in zip(COSTS["road"],COSTS["settlement"]))

def settings(raw):
    if type(raw) is not dict or set(raw)!={"follow","quality"} or type(raw["follow"]) is not bool:
        raise ValueError("Invalid persistent port plan")
    return raw["follow"],read_first({"quality":raw["quality"],"weight":1.5})

def road_cost(target,b,r,seat,limit=2):
    if not settlement_site_open(b,target):return None
    roots={i for i,p in enumerate(b) if p and p[0]==seat}
    roots.update(i for e,p in enumerate(r) if p==seat for i in EDGES[e] if not b[i] or b[i][0]==seat)
    visited=set(roots)
    todo=deque((i,0) for i in sorted(roots))
    while todo:
        i,n=todo.popleft()
        if i==target:return n if n+r.count(seat)<=15 else None
        if n>=limit:continue
        for e in INCIDENT[i]:
            if r[e] is not None:continue
            x,y=EDGES[e];j=y if x==i else x
            if j in visited or b[j] is not None:continue
            todo.append((j,n+1));visited.add(j)
    return None

def live_port(v,target):
    p=v.seat
    if not settlement_site_open(v.buildings,target):return False
    if sum(6-abs(7-v.board.numbers[t]) for t in TOUCHES[target] if v.board.numbers[t])<5:return False
    after=v.buildings[:target]+((p,1),)+v.buildings[target+1:]
    return any(bank_rate(v.board.ports,after,p,i)<bank_rate(v.board.ports,v.buildings,p,i) for i in range(5))

class PortFollowBot(FirstPortRoadBot):
    def __init__(self,*args,offer,port_follow):
        use_follow,first=port_follow
        super().__init__(*args,offer=offer,first_port_road=first)
        self.follow=use_follow
        self.target=None
        self.follow_considered=0
        self.follow_changed=0

    def choose(self,v):
        locked=bool(self.cert_queue)
        selected=super().choose(v)
        if selected.kind=="road" and first_road(v):
            _,self.target,_=options(v,selected.args[0],self.first_port_road[0])
            return selected
        p=v.seat;t=self.target
        if (not self.follow or t is None or locked or self.last_certificate or self.last_winning_quote or
                v.phase!="main" or v.offer is not None or v.turn>36 or max(v.scores)>=8 or v.scores[p]>=6 or
                selected.kind not in ("road","end","settlement") or v.buildings.count((p,1))>=5 or not live_port(v,t)):
            return selected
        dist=road_cost(t,v.buildings,v.roads,p)
        if dist is None:return selected
        if dist==0 and selected.kind=="settlement":
            optionset=[a for a in v.actions if a.kind=="settlement" and a.args==(t,)]
            if optionset and optionset[0]!=selected:
                self.follow_considered+=1
                if self.score(v,optionset[0])+1.25>self.score(v,selected):
                    self.follow_changed+=1
                    return optionset[0]
        if not dist or selected.kind=="settlement":return selected
        if selected.kind=="end" and (dist!=1 or not covers(v.hand,FULL) or
                                     any(x.kind in ("settlement","city") for x in v.actions)):
            return selected
        if selected.kind=="road" and build_deficit(tuple(h-c for h,c in zip(v.hand,COSTS["road"])),COSTS["settlement"])>2:
            return selected
        pips_margin=1.55 if dist==1 else .85
        ref=self.score(v,selected)
        if ref>=100:return selected
        best=selected;top=ref+.05
        for a in v.actions:
            if a.kind!="road":continue
            i=a.args[0]
            roads=v.roads[:i]+(p,)+v.roads[i+1:]
            if road_cost(t,v.buildings,roads,p)!=dist-1:continue
            base=self.score(v,a)
            score=base+pips_margin
            if a==selected:return selected
            if score>top and base<100:best,top=a,score
        if best!=selected:
            self.follow_considered+=1
            self.follow_changed+=1
        return best

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return PortFollowBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),port_follow=settings(c["port_follow"]))
