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
    assert {"fit_mixed","fit_strict","fit_mirror"} <= rows.keys()
    for mode in ("conservative","mirror","strong"):
        if mode in original and mode not in rows and "results" in original[mode]:rows[mode]=original[mode]["results"]
    rollout=report.pop("coverage_rows")
    assert len(rollout)==864
    a.output.mkdir(exist_ok=True)
    stem=a.output/"challenger-89-behavior-filter"
    blob=gzip.compress(json.dumps(rows,sort_keys=True,separators=(",",":")).encode(),compresslevel=9,mtime=0)
    path=stem.with_suffix(".boards.json.gz")
    path.write_bytes(blob)
    report["raw_data"]={"path":str(path),"bytes":len(blob),"sha256":sha256(blob).hexdigest(),
                        "columns":["board_seed","wins","games","unfinished","focal_points_sum"]}
    fit_bytes=gzip.compress(json.dumps(rollout,separators=(",",":")).encode(),compresslevel=9,mtime=0)
    fit_path=stem.with_suffix(".rollouts.json.gz")
    fit_path.write_bytes(fit_bytes)
    report["coverage_data"]={"path":str(fit_path),"bytes":len(fit_bytes),"sha256":sha256(fit_bytes).hexdigest(),
          "columns":report["coverage_columns"],"disagreement_record":["global_step","turn","phase","champion_action","candidate_action"],
          "action":["kind","exact_arguments"]}
    report["fit_protocol"]={
        "same_game_history":"evict each shadow at first executed legal action mismatch, roll the champion to terminal",
        "math":"only divergent champion losses can become new wins on those exact games; this is not a win forecast",
        "separation":"coverage boards are used only to eliminate nearly identical policies before full-game fitting",
        "crosscheck":"exact clone and full independent simulation agree on unchanged games and first divergence",
        "promotion":"the official strong, strict, mirror, and full confirmation panels use fresh boards and unchanged thresholds",
    }
    report["native"]=json.loads(a.native.read_text())
    report["audit"]=json.loads(a.audit.read_text())
    stem.with_suffix(".json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(report["raw_data"])

if __name__=="__main__":main()
