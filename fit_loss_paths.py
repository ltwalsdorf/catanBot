"""Train an early-game outcome probe, not a playing policy."""
import argparse
import gzip
import json
import math
from collections import defaultdict
from random import Random
from pathlib import Path
from statistics import mean, pstdev

from audit_loss_paths import SEED
from train_planning_v2 import save

FIT_BOARDS = 30
BASE = ("own_public", "leading_rival_public")
PLUS = BASE + ("structure_vp", "paid_city", "paid_settlement", "connected_sites")


def row(r):
    if "censored" in r or "6" not in r["snapshots"]:
        return None
    x = r["snapshots"]["6"]
    return (x[0],x[1],x[2],int(r["first"].get("city",10000)<=6),
            int(r["first"].get("settlement",10000)<=6),x[4]), int(r["winner"]==r["seat"])


def logistic(t):
    return 1/(1+math.exp(-max(-40,min(40,t))))


def fit(rows,n):
    means = [mean(x[i] for x,_ in rows) for i in range(n)]
    devs = [pstdev(x[i] for x,_ in rows) or 1 for i in range(n)]
    zs = [([1]+[(x[i]-means[i])/devs[i] for i in range(n)],y) for x,y in rows]
    w = [0.]*(n+1)
    # Fixed, predeclared L2 on standardized slopes; intercept is unpenalized.
    for _ in range(400):
        grad = [0.]*(n+1)
        for z,y in zs:
            e = logistic(sum(b*a for b,a in zip(w,z)))-y
            for i,a in enumerate(z): grad[i] += e*a
        for i in range(n+1):
            w[i] -= .2*(grad[i]/len(zs)+(.05*w[i] if i else 0))
    return dict(features=BASE if n==len(BASE) else PLUS,means=means,devs=devs,weights=w)


def predict(model,x):
    t = model["weights"][0]+sum(b*(a-m)/s for b,a,m,s in
        zip(model["weights"][1:],x,model["means"],model["devs"]))
    return logistic(t)


def evaluate(rows,models):
    observed = []
    for r in rows:
        xy = row(r)
        if xy is None:continue
        x,y = xy
        predicted = {k:predict(m,x) for k,m in models.items()}
        observed.append(dict(seed=r["seed"],seat=r["seat"],won=y,predicted=predicted))
    diff = defaultdict(list)
    for r in observed:
        y, q = r["won"], r["predicted"]
        diff[r["seed"]].append((q["score_only"]-y)**2-(q["score_and_economy"]-y)**2)
    by_board = [mean(x) for x in diff.values()]
    rng = Random(221)
    draws = sorted(mean(rng.choices(by_board,k=len(by_board))) for _ in range(5000))
    return dict(games=len(observed),excluded=len(rows)-len(observed),boards=len(by_board),
        observed=observed,brier={k:mean((r["predicted"][k]-r["won"])**2 for r in observed) for k in models},
        board_weighted_brier_gain=mean(by_board),bootstrap_ci95=[draws[125],draws[4874]])


def run(raw):
    tr = [r for r in raw["ordinary"] if r["seed"]<SEED+FIT_BOARDS]
    data = [xy for r in tr if (xy:=row(r)) is not None]
    models = {"score_only":fit(data,len(BASE)),"score_and_economy":fit(data,len(PLUS))}
    return dict(experiment="221-probe",diagnostic_only=True,seed=SEED,training_games=len(data),
        fit_board_offsets=[0,FIT_BOARDS-1],held_board_offsets=[FIT_BOARDS,47],
        design="Fit two fixed L2 logistic probes on ordinary boards only. Only features available to focal at its sixth completed turn; private rival scores never enter. A game ending before that snapshot does not receive a prediction. Both held panels use board seeds excluded from fitting; conservative is a stress test with the same held seeds. This tests predictive association, never placement causality or a playable improvement.",
        models=models,held={k:evaluate([r for r in rows if r["seed"]>=SEED+FIT_BOARDS],models)
        for k,rows in raw.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    with gzip.open(a.raw,"rt") as f:
        report=run(json.load(f))
    save(a.output,report)
    print(report["training_games"],{k:(v["games"],v["brier"]) for k,v in report["held"].items()})

if __name__=="__main__":main()
