"""Archive exact two-cycle settlement traces and normal-dice result panels."""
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
    boards={}
    for k in tuple(report):
        if k.endswith("_boards_raw"):boards[k[:-11]]=report.pop(k)
        elif isinstance(report[k],dict) and "results" in report[k]:
            report[k].pop("results")
    assert (report["candidate"] is None) == (not boards)
    fit=report.pop("counterfactual_raw")
    a.output.mkdir(exist_ok=True)
    stem=a.output/"challenger-105-road-completion"
    for kind,record in (("boards",boards),("counterfactual",fit)):
        blob=gzip.compress(json.dumps(record,sort_keys=True,separators=(",",":")).encode(),compresslevel=9,mtime=0)
        path=stem.with_suffix("."+kind+".json.gz")
        path.write_bytes(blob)
        report[kind+"_data"]={"path":str(path),"bytes":len(blob),"sha256":sha256(blob).hexdigest()}
    report["boards_data"]["columns"]=["board_seed","wins","games","unfinished","focal_points_sum"]
    report["counterfactual_data"].update(
        columns=["seed","board_offset","focal_seat","strict","case"],
        case_columns=["turn","anchor_edge","alternative_edge","features","anchor_sites","alternative_sites","anchor_tapes","alternative_tapes"],
        tape_columns=["win","final_margin","two_cycle_point_gain","settlements"],
        settlement_columns=["vertex","elapsed_global_turns","in_project_catchment"])
    report["native"]=json.loads(a.native.read_text())
    report["audit"]=json.loads(a.audit.read_text())
    stem.with_suffix(".json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(report["boards_data"],report["counterfactual_data"])

if __name__=="__main__":main()
