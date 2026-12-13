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
    assert len(rollout)==report["fit_diagnostics"]["games"]
    a.output.mkdir(exist_ok=True)
    stem=a.output/"challenger-86-finish-hazard"
    blob=gzip.compress(json.dumps(rows,sort_keys=True,separators=(",",":")).encode(),compresslevel=9,mtime=0)
    path=stem.with_suffix(".boards.json.gz")
    path.write_bytes(blob)
    report["raw_data"]={"path":str(path),"bytes":len(blob),"sha256":sha256(blob).hexdigest(),
                        "columns":["board_seed","wins","games","unfinished","focal_points_sum"]}
    report["forecast_data"]={}
    for mode,strict in (("mixed",False),("strict",True)):
        data=[r for r in rollout if r[3]==strict]
        fit_bytes=gzip.compress(json.dumps(data,separators=(",",":")).encode(),compresslevel=9,mtime=0)
        fit_path=stem.with_suffix(f".forecast-{mode}.json.gz")
        fit_path.write_bytes(fit_bytes)
        report["forecast_data"][mode]={"path":str(fit_path),"bytes":len(fit_bytes),"sha256":sha256(fit_bytes).hexdigest(),
              "columns":["board_seed","board_offset","focal_seat","strict","winner","final_turn","observations"],
              "observation":["turn","phase","target_seat","next_target_visit","public_context_vector"]}
    report["fit_protocol"]={
        "held_out_board_offsets":"offset modulo 5 is zero, both regimes and all seats grouped by game board",
        "label":"target won no later than end of its first or second remaining visit",
        "intervention":"do not override protected winning sequences or offers",
        "score_only_ablation":"uses visible points and current turn context, not other public signals",
        "inference":"public state plus the acting seat's own known score; legal-trade readiness delta from public posterior",
    }
    report["native"]=json.loads(a.native.read_text())
    report["audit"]=json.loads(a.audit.read_text())
    stem.with_suffix(".json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(report["raw_data"])

if __name__=="__main__":main()
