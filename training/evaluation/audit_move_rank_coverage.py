"""Coverage calibration and independent action-level audit; terminal games decide releases."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import ceil
from pathlib import Path

from audit_move_rank_short_proposal import summarize
from fit_dense_value import CONTROL, PIN
from fit_move_rank_replicated import fit, read
from planning_move_rank_coverage import ARCH, METHODS, decode, proposal
from planning_move_rank_short_proposal import NAMES, settings
from train_planning_v2 import save

COVERAGE = .20
FOLDS = 6
FIT_PIN = "b9a84495d38482f6939546c0fbabc5cceff694900fcbaaccd139617c756fc696"


def eligible(rows):
    return [r for r in rows if r["target"] == "economic" and r["position"]]


def features(r):
    return [x["features"] for x in r["position"]["actions"]]


def quantile(scores):
    scores=sorted(scores)
    if not scores:
        raise ValueError("No context scores")
    return scores[len(scores) - max(1,ceil(COVERAGE*len(scores)))]


def thresholds(rows, heads):
    return {m:quantile([proposal(features(r),heads,m)[1] for r in rows])
            for m in METHODS}


def evaluate(rows, heads, cutoff):
    out={m:[] for m in METHODS}
    for r in rows:
        f=features(r)
        options=r["position"]["actions"]
        for method in METHODS:
            idx, score = proposal(f, heads, method)
            if score < cutoff[method]:
                idx=0
            a,b=options[0],options[idx]
            if len(a["tapes"])!=len(b["tapes"]) or len(a["tapes"]) not in (8,16):
                raise ValueError("Unexpected tape support")
            paired=list(zip(b["tapes"],a["tapes"]))
            out[method].append(dict(seed=r["seed"],seat=r["seat"],strict=r["strict"],
             stratum=r["stratum"],order=r["order"],index=idx,edits=bool(idx),predicted_score=score,
             change=f"{a['action'][0]} -> {b['action'][0]}",
             terminal=[x[0]-y[0] for x,y in paired],near=[x[2]-y[2] for x,y in paired]))
    return out


def panels(results):
    return {m:{name:summarize([r for r in rr if r["strict"]==strict])
               for name,strict in (("ordinary",False),("strict",True))}
            for m,rr in results.items()}


def cv(rows):
    # Allocate complete boards to folds, balanced within dataset and regime.
    groups={}
    for r in rows:
        groups.setdefault((r["dataset"],r["strict"]),set()).add(r["seed"])
    fold={s:i%FOLDS for ss in groups.values() for i,s in enumerate(sorted(ss))}
    merged={m:[] for m in METHODS}
    sets=[]
    for k in range(FOLDS):
        train=[r for r in rows if fold[r["seed"]]!=k]
        test=[r for r in rows if fold[r["seed"]]==k]
        assert not ({r["seed"] for r in train}&{r["seed"] for r in test})
        model=fit(train,test)
        heads=settings(model)
        cutoff=thresholds(eligible(train),heads)
        for method,rr in evaluate(eligible(test),heads,cutoff).items():
            merged[method].extend(rr)
        sets.append(dict(i=k,thresholds=cutoff,train_boards=len({r["seed"] for r in train}),
                         test_boards=sorted({r["seed"] for r in test})))
    return dict(folds=sets,panels=panels(merged))


def main():
    p=ArgumentParser(description=__doc__)
    for k in ("prior-fit","development","fresh","heads","output","model"):
        p.add_argument("--"+k,required=True,type=Path,action="append" if k=="prior-fit" else "store")
    a=p.parse_args()
    if len(a.prior_fit)!=2:
        p.error("Expected the two historical fitting cohorts")
    training=[]
    audits=[]
    seeds=set()
    refs=[]
    for dataset,path in enumerate(a.prior_fit+[a.development,a.fresh]):
        report,rows=read(path)
        if tuple(report["meta"]["features"])!=NAMES or report["meta"]["champion_sha256"]!=PIN:
            raise ValueError("Schema/incumbent mismatch")
        ss={r["seed"] for r in rows}
        if seeds&ss:
            raise ValueError("Shared board across source cohorts")
        seeds|=ss
        refs.append(report["raw_sha256"])
        for r in rows:
            r["dataset"]=dataset
        if dataset<2:
            training.extend(r for r in rows if r["fold"]=="fit")
        else:
            audits.append(eligible(rows))
    frozen=a.heads.read_bytes()
    if sha256(frozen).hexdigest()!=FIT_PIN or report["meta"]["seed"]!=30547000:
        raise ValueError("Expected pinned heads and sealed new cohort")
    heads=settings(json.loads(frozen))
    cutoff=thresholds(audits[0],heads)  # Context features only: no branch outcomes.
    development=dict(economic_contexts=len(audits[0]),thresholds=cutoff)
    results=evaluate(audits[1],heads,cutoff)
    scored=panels(results)
    screen=all(p["edited_boards"]>=8 and min(p["near_halves"])>0 and
               min(p["terminal_halves"])>=0 and p["terminal_delta"]>0
               for p in scored["guarded"].values())
    docs=Path("docs")
    i={r["id"]:r for r in json.loads((docs/"bots.json").read_bytes())}
    champion=(docs/i[CONTROL]["path"]).read_bytes()
    if sha256(champion).hexdigest()!=PIN:
        raise ValueError("Wrong opponent")
    config=dict(short_coefficients=heads[0],terminal_coefficients=heads[1],
                threshold=cutoff["guarded"])
    decode(config)
    candidate=dict(json.loads(champion),architecture=ARCH,move_rank=config)
    report=dict(candidate=candidate,heads_sha256=FIT_PIN,dataset_sha256=refs[-1],
                fit_data_sha256=refs[:2],calibration_sha256=refs[2],target_coverage=COVERAGE,
                development=development,cross_fit=cv(training),panels=scored,choices=results,
                eligible_for_screen=screen,
                gate="At least eight edited boards per regime, both halves positive near term and nonnegative terminal, positive overall terminal in each regime")
    save(a.output,report)
    a.model.write_text(json.dumps(candidate,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps({k:report[k] for k in ("development","cross_fit","panels","eligible_for_screen")},indent=2))


if __name__=="__main__":
    main()
