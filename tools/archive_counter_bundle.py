"""Archive the exact fit decisions, independent game rows, and a concise report."""
import argparse,gzip,json,hashlib
from pathlib import Path
from collections import Counter,defaultdict

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--audit",type=Path,required=True)
    p.add_argument("--native",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    r=json.loads(a.input.read_text())
    assert r.get("decision") and not r["smoke"]
    a.output.mkdir(exist_ok=True)
    stem="challenger-68-counter-bundle"
    def write(s,data):
        f=a.output/(stem+s)
        raw=json.dumps(data,sort_keys=True,separators=(",",":")).encode()
        if s.endswith(".gz"):raw=gzip.compress(raw,compresslevel=9,mtime=0)
        f.write_bytes(raw)
        return {"path":str(f),"sha256":hashlib.sha256(raw).hexdigest(),"bytes":len(raw)}
    fit=r.pop("fit_rows")
    horizon=defaultdict(Counter)
    for _,_,_,_,decision in fit:
        if decision is None:continue
        for _,alternative,anchor in decision[5]:
            for label,outcome in (("alternative",alternative),("anchor",anchor)):
                score,kind,replies,build,own=outcome[2]
                horizon[label]["confirmed_original_terms"]+=kind=="same"
                horizon[label]["confirmed_countered_terms"]+=kind=="amended"
                horizon[label]["recipient_built_point"]+=bool(build)
                horizon[label]["focal_built_point"]+=bool(own)
    r["fit"]["diagnostic_horizon_counts"]=horizon
    boards={k:r.pop(k) for k in ("train_boards_raw","strict_train_boards_raw","screen_boards_raw")}
    for group in ("conservative","strong","mirror"):
        if group in r:boards[group]=r[group].pop("results")
    r["audit"]=json.loads(a.audit.read_text())
    r["native"]=json.loads(a.native.read_text())
    r["data_schema"]={
      "fit_row":["board_seed","board_index","focal_seat","conservative","decision_or_null"],
      "decision":["turn","feature_delta","posterior_affordability_delta","original_offer_args","alternative_offer_args","tapes","alternative_and_original_fundability"],
      "offer_args":["target","give","take"],
      "tape":["dice_seed","legal_alternative_outcome","legal_anchor_outcome"],
      "outcome":["focal_win","final_points_margin","near_term_trade"],
      "near_term_trade":["value","same_or_amended_or_unclosed","public_replies","recipient_point_builds","focal_point_builds"],
      "board_row":["board_seed","wins","games","unfinished","sum_focal_points"]}
    r["raw_data"]={"fit":write(".pairs.json.gz",fit),"tournaments":write(".boards.json.gz",boards)}
    f=a.output/(stem+".json")
    f.write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")
    print(f, json.dumps(r["raw_data"]))

if __name__=="__main__":main()
