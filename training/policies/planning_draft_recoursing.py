"""Price return-pick fallbacks after a plausible first deviation in the snake draft."""
from math import isfinite
from planning_snake import BLOCK,board_features,legal_mask,pair_value,proxy_order
from planning_winning_offer import (WinningOfferBot,policy as previous,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import SETUP

ARCH="planning-draft-recoursing-v1"


def settings(c):
    if type(c) is not dict or set(c)!={"recourse","weight"}:
        raise ValueError("Invalid draft recourse settings")
    re,w=c["recourse"],c["weight"]
    if type(re) is not bool or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=3:
        raise ValueError("Invalid draft robustness scale")
    return re,w


def rollout(profiles,mask,owners,sequence,style,changed=None):
    h=list(owners)
    picks=[]
    alt=None
    for index,p in enumerate(sequence):
        ordered=(i for i in proxy_order(profiles,h[p],style) if mask&(1<<i))
        best=next(ordered,None)
        if best is None:return mask,None
        if index==0:alt=next(ordered,None)
        chosen=changed if index==0 and changed is not None else best
        if chosen==changed and not mask&(1<<chosen):raise ValueError("Illegal deviation")
        picks.append(chosen)
        mask&=~BLOCK[chosen]
        if h[p] is None:h[p]=chosen
    return mask,alt


def fallback(profiles,mask,owners,sequence,style,ranked,recourse):
    root,alt=rollout(profiles,mask,owners,sequence,style)
    primary=next((value for site,value in ranked if root&(1<<site)),0.)
    if alt is None:return primary,primary
    # Matched static shock: remove the runner-up site's block from the
    # unchanged forecast. Dynamic forecast: take that runner-up instead of
    # the projected first selection, then re-draft the remaining picks.
    altered=(rollout(profiles,mask,owners,sequence,style,alt)[0] if recourse else root&~BLOCK[alt])
    recover=next((value for site,value in ranked if altered&(1<<site)),0.)
    return primary,recover


def rank_menu(bot,v,a,recourse):
    me=v.seat
    n=sum(b is not None for b in v.buildings)
    if (v.phase!="setup_settlement" or a.kind!="settlement" or not 0<=n<3
        or SETUP[n]!=me or not bot.lookahead.forecast):
        return ()
    owners=[next((j for j,b in enumerate(v.buildings) if b and b[0]==s),None) for s in range(4)]
    mask=legal_mask(v.buildings)
    rest=SETUP[n+1:]
    sequence=rest[:rest.index(me)]
    p=bot.lookahead
    profiles=board_features(v.board)
    legal=[(x,bot.score(v,x)) for x in v.actions if x.kind=="settlement"]
    choices=sorted(legal,key=lambda x:-x[1])[:14]
    if a not in [x for x,_ in choices]:choices.append((a,bot.score(v,a)))
    rows=[]
    for x,base in choices:
        vertex=x.args[0]
        m=mask&~BLOCK[vertex]
        owners[me]=vertex
        ranked=sorted(((j,pair_value(profiles,vertex,j,p)) for j in range(len(BLOCK))
                       if m&(1<<j)),key=lambda row:(-row[1],row[0]))
        vals=[fallback(profiles,m,owners,sequence,s,ranked,recourse) for s in range(3)]
        nominal=[z[0] for z in vals]
        reroute=[z[1] for z in vals]
        prior=base+p.forecast*(sum(nominal)/3+p.floor*min(nominal))/(1+p.floor)
        # Use a mixture rather than assuming the simulated deviation always occurs.
        change=sum(q-u for u,q in vals)/3
        rows.append((x,prior,change,sum(nominal)/3,sum(reroute)/3))
    return rows


class DraftRecoursingBot(WinningOfferBot):
    def __init__(self,*args,offer,draft_recoursing):
        super().__init__(*args,offer=offer)
        self.draft_recoursing=draft_recoursing
        self.recourse_info=None

    def choose(self,v):
        self.recourse_info=None
        lock=bool(self.cert_queue)
        a=super().choose(v)
        re,w=self.draft_recoursing
        if not w or lock or self.last_certificate or self.last_winning_quote:return a
        rows=rank_menu(self,v,a,re)
        if not rows:return a
        ref=next(r for r in rows if r[0]==a)
        alternatives=[(r[1]-ref[1]+w*(r[2]-ref[2]),r) for r in rows if r[0]!=a and r[1]>=ref[1]-1.25
                      and r[2]>ref[2]]
        best,row=max(alternatives,key=lambda z:z[0],default=(0.,ref))
        if best<=.035:row=ref
        self.recourse_info=(a,row[0],ref[3],ref[4],row[3],row[4])
        return row[0]


def policy(seed,seat,model):
    if model.get("architecture")!=ARCH:return previous(seed,seat,model)
    return DraftRecoursingBot(seed,seat,parameters(model["parameters"]),read_snake(model["snake"]),
        read_cards(model["cards"]),read_counter(model["counteroffer"]),read_monopoly(model["monopoly"]),
        read_premium(model["trade_premium"]),read_defense(model["trade_defense"]),
        read_commit(model["commit_finish"]),offer=read_offer(model["winning_offer"]),
        draft_recoursing=settings(model["draft_recoursing"]))
