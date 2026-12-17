"""Audit historical fit-only provenance, replay feature schema, and fitted models."""
import argparse
from collections import Counter
from math import isfinite
import json
from pathlib import Path

from audit_coverage_first_rank import read
from train_planning_v2 import save
import train_pooled_economic_rank as t


def audit(report,corpus,models):
    raw,_,n=t.collect()
    if report["fresh_validation"] or report["raw_rows"]!=n or report["deduplicated_rows"]!=len(raw):
        raise ValueError("Wrong source accounting")
    if report["features"]!=list(t.FEATURES) or report["sources"]!=t.EXPECTED:
        raise ValueError("Unpinned source or feature schema")
    for p,q in zip(corpus,raw,strict=True):
        if {k:v for k,v in p.items() if k!="menu"}!=q:
            raise ValueError("Archived contrast or matched outcomes changed during replay")
        a,b=p["menu"]
        if [r["move"] for r in (a,b)]!=q["actions"] or any(
            len(i["x"])!=len(t.FEATURES) or not all(map(isfinite,i["x"])) for i in (a,b)):
            raise ValueError("Wrong candidate or feature vector")
        for side in (a,b):
            x=dict(zip(t.FEATURES,side["x"],strict=True))
            if any(x["action_"+k]!=int(side["move"][0]==k) for k in t.KINDS):
                raise ValueError("Action channels not correctly encoded")
    if Counter(r["archive"] for r in corpus)!=report["by_archive"]:
        raise ValueError("Archive contribution mismatch")
    if any(t.fit(corpus,v)!=models[k] for k,v in (("compact",False),("context",True))):
        raise ValueError("Pooled models do not reproduce")
    if t.diagnostics(corpus)!=report["leave_archive_out"]:
        raise ValueError("Cross-archive diagnostics do not reproduce")
    return dict(archives=list(t.ARCHIVES),fit_only=True,prior_held_excluded=True,
                duplicate_pairs_removed=n-len(raw),exact_source_contrasts=len(raw),
                matched_futures=sum(len(r["tapes"]) for r in corpus),fresh_validation=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    c=read(a.report.with_suffix(".corpus.json.gz"),r["corpus_sha256"],True)
    m=read(a.report.with_suffix(".model.json"),r["model_sha256"])
    save(a.out,audit(r,c,m))


if __name__=="__main__":
    main()
