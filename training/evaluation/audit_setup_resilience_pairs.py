"""Audit setup proposal provenance, paired trading tails, and exact replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path

import train_setup_resilience_pairs as job


def audit(path):
    r=json.loads(path.read_bytes())
    init,pins=job.setup()
    if pins!=r["pins"]:
        raise ValueError("Policy or source pins differ")
    files={}
    for name,digest in r["files"].items():
        b=path.with_suffix(".model.json" if name=="model" else f".{name}.json.gz").read_bytes()
        if sha256(b).hexdigest()!=digest:
            raise ValueError("Archive digest mismatch")
        files[name]=json.loads(b if name=="model" else gzip.decompress(b))
    seen_boards=set()
    tape_ids=set()
    work,expected=[],[]
    for f in ("fit","hold"):
        rows=files.get(f+"-census",[])
        if not rows:
            continue
        keys=[tuple(q[k] for k in job.base.fw.KEYS) for q in rows]
        boards={q["seed"] for q in rows}
        if keys!=job.jobs(f) or boards&seen_boards or job.coverage(rows)!=r["coverage"][f]:
            raise ValueError("Wrong split or support")
        seen_boards.update(boards)
        plan=job.select(rows,f)
        observed=files.get(f+"-labels",[])
        plain=[dict(q,position={k:v for k,v in q["position"].items() if k not in ("tapes","outcomes")}) for q in observed]
        if plain!=plan:
            raise ValueError("Non-reproducible selection")
        for a,b in zip(observed[::2],observed[1::2],strict=True):
            p=a["position"]
            actions=p["actions"]
            if (len({q[0] for k,q in actions if k=="settlement"})!=len(actions)
                or p["fixed"]["nominal"]==p["fixed"]["robust"] or p["fixed"]["natural"]!=0):
                raise ValueError("Fixed roles or unique action identities differ")
            if (a["strict"] or not b["strict"] or a["seed"]!=b["seed"] or a["seat"]!=b["seat"]
                or p["tapes"]!=b["position"]["tapes"] or p["tapes"]!=job.keys(a,job.TAPES[f])
                or tape_ids.intersection(p["tapes"])):
                raise ValueError("Tail crossing or chance tape mismatch")
            for q in (a,b):
                if len(q["position"]["outcomes"])!=len(p["tapes"]) or any(len(t)!=len(actions) for t in q["position"]["outcomes"]):
                    raise ValueError("Missing policy branch")
            tape_ids.update(p["tapes"])
        if observed:
            if job.metrics(observed,files["model"])!=r[f]:
                raise ValueError("Reported metric mismatch")
            work.extend((q,job.TAPES[f]) for q in plain[:2])
            expected.extend(observed[:2])
    if "model" in files and dict(plain=job.fit(files["fit-labels"],False),full=job.fit(files["fit-labels"],True))!=files["model"]:
        raise ValueError("Frozen fit differs")
    if ("hold" in r and job.gate(r["hold"]))!=r["gate"]:
        raise ValueError("Gate mismatch")
    with ProcessPoolExecutor(4,initializer=job.core.core.init,initargs=init) as pool:
        if list(pool.map(job.label,work))!=expected:
            raise ValueError("Matched prefix or terminal replay differs")
    return dict(replayed=len(work),shared_style_tapes=len(tape_ids),disjoint=True,gate=r["gate"])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    out=audit(a.input)
    job.save(a.output,out)
    print(out)


if __name__=="__main__":
    main()
