"""Archive completed challenger report and exact board/audit rows."""
import argparse
import gzip
from hashlib import sha256
import json, pathlib,re


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=pathlib.Path,required=True)
    parser.add_argument("--prefix",type=pathlib.Path,required=True)
    args=parser.parse_args()
    d=args.run
    r=json.loads((d/"train.json").read_text())
    native=json.loads((d/"native.json").read_text())
    tests=(d/"tests.log").read_text()
    assert re.search(r"OK \(skipped=1\)",tests)
    assert len(native["games"])>=12 and len({x["candidate"] for x in native["games"]})==4
    raw={}
    for k,v in r.items():
        if k.endswith("_boards_raw"):raw[k]=v
    for k,values in (("pilot",r["pilot"]),("audit",r["audit"])):
        raw[k]={}
        for arm,detail in values.items():
            raw[k][arm]=detail.pop("rows")
    for k in list(raw):
        if k.endswith("_boards_raw"):r.pop(k)
    base=args.prefix
    def write(s,b):
        pathlib.Path(str(base)+s).write_bytes(b)
    b=gzip.compress(json.dumps(raw,separators=(",",":"),sort_keys=True).encode(),mtime=0)
    write(".boards.json.gz",b)
    r.update(board_audit_sha256=sha256(b).hexdigest(),native_play=native,
             unittest_count=int(re.search(r"Ran (\d+) tests",tests)[1]),
             unittest_skips=1,previous_related=[60,109,116,118],source_format={
             "geometry":"pair [champion action, legal alternative], nodes plus typed neighbor features, scale 10000",
             "teacher_gap":"champion alternative score minus champion selected score; used for analysis not as input",
             "game_weights":"pair weight so source games contribute equally",
             "index":["board_seed","focal_seat","opponent_order","strict","turn","setup","action_kind","context_index"],
             "held":"first 12 boards of each 48-board regime; six opponent permutations twice per held seat"})
    write(".json",(json.dumps(r,indent=2,sort_keys=True)+"\n").encode())

if __name__=="__main__":main()
