"""Describe which constraints limit a deterministic trade substitute on fresh boards."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from dataclasses import replace
from planning_certified_finish import initial
from planning_trade_defense import active_seat,payer_bundles
from planning_trade_substitute import CONF,CANCEL,best
from resource_tracker import change
from run import Simulation
from train_trade_substitute import init
import train_discard_horizon as runner
import validate_strong as standard

def check(job):
    seed,i,seat,strict=job
    s=Simulation(seed,runner.seats_for(runner._INCUMBENT,seed,seat,standard.ORDERS[i%6],strict),
                 resource_observers=True)
    count=Counter()
    for _ in range(15000):
        if s.game.winner is not None:
            count["finished"]+=1
            return count
        bot,v=s.decision()
        pending=bool(getattr(bot,"cert_queue",()))
        a=bot.choose(v)
        if v.seat==seat and a==CONF and v.offer is not None:
            count["focal_confirm"]+=1
            if seat!=active_seat(v):count["off_turn"]+=1
            elif pending or bot.last_certificate or bot.last_winning_quote or CANCEL not in v.actions or v.scores[seat]>=9:
                count["protected_or_near_win"]+=1
            else:
                rival,give,take=payer_bundles(v.offer,seat)
                if sum(give)<sum(take):count["positive_card_premium_preserved"]+=1
                else:
                    root=initial(v)
                    ca=best(v,root)
                    tr=best(v,replace(root,hand=change(v.hand,give,take)))
                    if ca is None:count["no_same_turn_point_without_trade"]+=1
                    elif tr is None:count["trade_has_no_same_turn_point_comparator"]+=1
                    elif ca[0]<tr[0] or ca[-1]+1e-7<tr[-1]-.07:count["substitute_weaker_on_board"]+=1
                    elif sum(ca[4].hand)<sum(tr[4].hand)-1:count["substitute_too_expensive"]+=1
                    else:count["competitive"]+=1
        s.advance(a)
    raise RuntimeError("Unfinished diagnostic board")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    c={z["id"]:z for z in json.loads((a.pages/"bots.json").read_text())}
    exact=json.loads((a.pages/c["planning-robust-evolution-70"]["path"]).read_text())
    g=(a.pages/c["graph-imitation"]["path"]).read_bytes()
    counts={"seed":14368000,"boards_per_mode":30}
    with ProcessPoolExecutor(max_workers=7,initializer=init,initargs=(str(a.pages/"runtime"),exact,g)) as pool:
        for n,flag in (("mixed",False),("strict",True)):
            total=Counter()
            for c in pool.map(check,[(14368000+int(flag)*300+i,i,p,flag) for i in range(30) for p in range(4)],chunksize=2):
                total.update(c)
            assert sum(x for k,x in total.items() if k not in ("finished","focal_confirm"))==total["focal_confirm"]
            counts[n]=dict(total)
    a.output.write_text(json.dumps(counts,sort_keys=True,indent=2)+"\n")
    print(counts,flush=True)

if __name__=="__main__":main()
