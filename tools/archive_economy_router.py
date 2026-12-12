"""Compress exact paired rows; keep all candidate weights and metrics inspectable."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

def main():
    p=ArgumentParser(description=__doc__)
    for name in ("input","audit","native","output"):p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    report=json.loads(a.input.read_text())
    assert report.get("decision") and not report["smoke"]
    rows={}
    original=json.loads(a.input.read_text())
    for k in tuple(report):
        if k.endswith("_boards_raw"):rows[k[:-11]]=report.pop(k)
        elif isinstance(report[k],dict) and "results" in report[k]:
            report[k].pop("results")
    assert {"train","strict_train","screen"} <= rows.keys()
    for mode in ("conservative","mirror","strong"):
        if mode in original:rows[mode]=original[mode]["results"]
    rollout=report.pop("rollout_samples")
    assert rollout and len(rollout)%6==0
    a.output.mkdir(exist_ok=True)
    stem=a.output/"challenger-88-economy-router"
    blob=gzip.compress(json.dumps(rows,sort_keys=True,separators=(",",":")).encode(),compresslevel=9,mtime=0)
    path=stem.with_suffix(".boards.json.gz")
    path.write_bytes(blob)
    report["raw_data"]={"path":str(path),"bytes":len(blob),"sha256":sha256(blob).hexdigest(),
                        "columns":["board_seed","wins","games","unfinished","focal_points_sum"]}
    fit_bytes=gzip.compress(json.dumps(rollout,separators=(",",":")).encode(),compresslevel=9,mtime=0)
    fit_path=stem.with_suffix(".rollouts.json.gz")
    fit_path.write_bytes(fit_bytes)
    report["rollout_data"]={"path":str(fit_path),"bytes":len(fit_bytes),"sha256":sha256(fit_bytes).hexdigest(),
          "columns":["mode","board_seed","focal_seat","specialist","opening_economy_profile","win","ending_focal_points"]}
    report["fit_protocol"]={
        "same_setup":"specialists and control use identical opening weights before the final snake placement",
        "role_lock":"first non-setup action observes settled income and picks one specialization; no switching between specialists",
        "early_router":"can return to normal weights once a seat shows eight points, permanently",
        "static_ablation":"best single specialist across all starts; measured but cannot advance as a router",
        "selection":"same unreplayed fitting games for router variants and ablation; then independent official benchmark",
    }
    report["native"]=json.loads(a.native.read_text())
    report["audit"]=json.loads(a.audit.read_text())
    stem.with_suffix(".json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(report["raw_data"])

if __name__=="__main__":main()
