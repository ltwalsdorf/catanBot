"""Verify expanded probes, frozen supported cohort and held policy outcome."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from audit_successor_response_rank import audit, audit_labels
import train_supported_successor_response as t
from train_planning_v2 import save


def verify(initial,expanded):
    original=audit(initial)
    a=json.loads(initial.read_bytes())
    b=json.loads(expanded.read_bytes())
    if (a["opened_labels"] or a["census_sha256"]!=b["census_sha256"]
        or b["source_sha256"]!=sha256(Path(t.__file__).read_bytes()).hexdigest()):
        raise ValueError("Expansion requires verified outcome-free initial plan")
    def get(k,z=True):
        return t.t.p.read(expanded.with_suffix(f".{k}.json"+(".gz" if z else "")),b[k+"_sha256"],z)
    census=t.t.p.read(initial.with_suffix(".census.json.gz"),a["census_sha256"],True)
    probes=get("probes")
    for fold,eligible in t.eligible(census).items():
        for row,e in zip(probes[fold],eligible,strict=True):
            if ({k:v for k,v in row.items() if k!="prefix_probe"}!=e or len(row["prefix_probe"])!=3
                or any(type(f) is not bool for f in row["prefix_probe"])):
                raise ValueError("Expanded probe rows differ")
    plan=t.schedule(probes)
    if plan!=get("plan"):
        raise ValueError("Expanded frozen plan differs")
    original["expanded_probe_menus"]={k:len(x) for k,x in probes.items()}
    if not plan:
        if b["diagnostic_pass"] or "fit_sha256" in b:
            raise ValueError("Unsupported expansion opened labels")
        return original
    return audit_labels(b, plan, get, original)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("initial",type=Path)
    p.add_argument("expanded",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    save(a.output,verify(a.initial,a.expanded))


if __name__=="__main__":
    main()
