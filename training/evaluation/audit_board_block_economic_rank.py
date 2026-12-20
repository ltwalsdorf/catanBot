"""Verify fresh menu coverage, fit-only calibration and replay samples."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

import train_board_block_economic_rank as job


def audit(path):
    report=json.loads(path.read_text())
    data={}
    suffix={"model":".model.json","census":".census.json.gz","labels":".labels.json.gz"}
    for key,digest in report["files"].items():
        raw=path.with_suffix(suffix[key]).read_bytes()
        assert sha256(raw).hexdigest()==digest
        data[key]=json.loads(raw if key=="model" else decompress(raw))
    corpus=job.load()
    assert job.calibration(corpus)==data["model"]
    assert [tuple(r[k] for k in job.prev.KEYS) for r in data["census"]]==job.jobs()
    assert not {r["seed"] for r in corpus}&{r["seed"] for r in data["census"]}
    assert job.prev.design.coverage(data["census"])==report["coverage"]
    selected=job.prev.design.select(data["census"],"hold")
    assert bool(selected)==("labels" in data)
    if selected:
        assert len(selected)==len(data["labels"])
        for r,q in zip(selected,data["labels"],strict=True):
            assert all(q[k]==r[k] for k in job.prev.KEYS)
            for k in ("actions","turn","step","stage"):
                assert r["position"][k]==q["position"][k]
            p=q["position"]
            assert p["tapes"]==job.prev.design.tapes(r,job.prev.TAPES["hold"])
            assert len(p["rollouts"])==len(p["tapes"]) and all(len(z)==2 for z in p["rollouts"])
        init,pins=job.prev.setup()
        assert report["pins"]==pins
        job.prev.core.core.init(*init)
        for i in range(0,len(selected),max(1,len(selected)//8)):
            replay=job.prev.label((selected[i],job.prev.TAPES["hold"]))
            assert json.loads(json.dumps(replay))==data["labels"][i]
        assert job.evaluate(data["labels"],data["model"])==report["held"]
    return {"fit_menus":len(corpus),"fresh_trajectories":len(data["census"]),"held_menus":len(selected),
            "report_sha256":sha256(path.read_bytes()).hexdigest(),"passed":True}


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--report",required=True,type=Path)
    ap.add_argument("--output",required=True,type=Path)
    a=ap.parse_args()
    result=audit(a.report)
    job.prev.save(a.output,result)
    print(result)
