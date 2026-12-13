"""Compress exact paired rows; keep all candidate weights and metrics inspectable."""
from argparse import ArgumentParser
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
    for k in tuple(report):
        if k.endswith("_boards_raw"):rows[k[:-11]]=report.pop(k)
        elif isinstance(report[k],dict) and "results" in report[k]:
            report[k].pop("results")
    assert all(f"fit{g}_{p}" in rows for g in (1,2) for p in ("mixed","strict"))
    a.output.mkdir(exist_ok=True)
    stem=a.output/"challenger-98-trade-commit-value"
    blob=gzip.compress(json.dumps(rows,sort_keys=True,separators=(",",":")).encode(),compresslevel=9,mtime=0)
    path=stem.with_suffix(".boards.json.gz")
    path.write_bytes(blob)
    report["raw_data"]={"path":str(path),"bytes":len(blob),"sha256":sha256(blob).hexdigest(),
                        "columns":["board_seed","wins","games","unfinished","focal_points_sum"]}
    contexts=report.pop("rollout_samples")
    tape=gzip.compress(json.dumps(contexts,separators=(",",":")).encode(),compresslevel=9,mtime=0)
    tape_path=stem.with_suffix(".rollouts.json.gz")
    tape_path.write_bytes(tape)
    report["rollout_data"]={"path":str(tape_path),"bytes":len(tape),"sha256":sha256(tape).hexdigest(),
         "sample_columns":["seed","board_offset","focal_seat","strict",["turn","other_seat","incumbent_action",
             "features","confirm_branches","cancel_branches"]],
         "branch_columns":["focal_win","other_win","focal_score_margin","focal_spends_this_turn",
             "focal_point_builds_this_turn","other_spends_next_main","other_point_builds_next_main",
             "game_ended_before_other_turn"]}
    report["native"]=json.loads(a.native.read_text())
    report["audit"]=json.loads(a.audit.read_text())
    stem.with_suffix(".json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(report["raw_data"])

if __name__=="__main__":main()
