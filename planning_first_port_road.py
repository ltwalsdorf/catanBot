"""Only reconsider the first free setup road to aim for a reachable port."""
from math import isfinite
from board import EDGES, road_expansion_sites
from planning_snake import board_features
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-first-port-road-v1"

def settings(cfg):
    if type(cfg) is not dict or set(cfg)!={"quality","weight"} or type(cfg["quality"]) is not bool:
        raise ValueError("Invalid first-road port settings")
    w=cfg["weight"]
    if type(w) not in (int,float) or not isfinite(w) or not 0<=w<=8:
        raise ValueError("Invalid first-road port weight")
    return cfg["quality"],w

def first_road(v):
    return (v.phase=="setup_road" and v.buildings.count((v.seat,1))==1 and
            v.seat not in v.roads and len(v.actions)>1)

def options(v,edge,quality):
    p=board_features(v.board)
    s=v.seat
    anchor=next(i for i,b in enumerate(v.buildings) if b==(s,1))
    existing=p[anchor][2]
    inv=p[anchor][0]
    claims={j:[] for j in range(len(v.buildings))}
    if quality:
        for i,road in enumerate(v.roads):
            if road is not None and road!=s:
                for j in EDGES[i]:claims[j].append(road)
    value=0.;target=None;distance=None
    for i,d in road_expansion_sites(v.buildings,v.roads,s,edge):
        if not 1<=d<=2:continue
        pips,_,ports=p[i]
        for port in ports:
            if port in existing:continue
            proximity=(1. if d==1 else .53)
            if quality:
                if claims[i]:proximity*=.50
                productive=min(1.,sum(pips)/10.)
                rate=.78 if port is None else .45+.65*min(1.,(inv[port]+pips[port])/8.)
                proximity*=rate*(.43+.57*productive)
            if proximity>value:
                value,target,distance=proximity,i,d
    return value,target,distance

class FirstPortRoadBot(WinningOfferBot):
    def __init__(self,*args,offer,first_port_road):
        super().__init__(*args,offer=offer)
        self.first_port_road=first_port_road
        self.evaluations=0
        self.edits=0

    def choose(self,v):
        a=super().choose(v)
        quality,weight=self.first_port_road
        if not weight or a.kind!="road" or not first_road(v):return a
        rows=[(x,self.score(v,x),options(v,x.args[0],quality)) for x in v.actions if x.kind=="road"]
        _,base,value=next(z for z in rows if z[0]==a)
        if not any(z[2][0]>value[0] for z in rows):return a
        self.evaluations+=1
        best=a
        threshold=.06
        for x,score,new in rows:
            # Strong coastal policy can give up some initial inland opportunity
            # but must actually improve a reachable legal port direction.
            if x==a or score<base-4 or new[0]<=value[0]:continue
            t=score-base+weight*(new[0]-value[0])
            if t>threshold:best,threshold=x,t
        self.edits+=best!=a
        return best

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return FirstPortRoadBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),first_port_road=settings(c["first_port_road"]))
