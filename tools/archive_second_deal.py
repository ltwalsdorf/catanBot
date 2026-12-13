"""Archive exact successful-trade opportunity traces and normal-dice result panels."""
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
    fit=report.pop("support_raw")
    a.output.mkdir(exist_ok=True)
    stem=a.output/"challenger-107-second-deal"
    for kind,record in (("boards",boards),("support",fit)):
        blob=gzip.compress(json.dumps(record,sort_keys=True,separators=(",",":")).encode(),compresslevel=9,mtime=0)
        path=stem.with_suffix("."+kind+".json.gz")
        path.write_bytes(blob)
        report[kind+"_data"]={"path":str(path),"bytes":len(blob),"sha256":sha256(blob).hexdigest()}
    report["boards_data"]["columns"]=["board_seed","wins","games","unfinished","focal_points_sum"]
    report["support_data"].update(
        columns=["seed","board_offset","focal_seat","strict","winner","end_after_confirmed","opportunities"],
        opportunity_columns=["turn","quote_kind","predicted_close","cards_given","cards_received"])
    report["native"]=json.loads(a.native.read_text())
    report["audit"]=json.loads(a.audit.read_text())
    stem.with_suffix(".json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(report["boards_data"],report["support_data"])

if __name__=="__main__":main()
