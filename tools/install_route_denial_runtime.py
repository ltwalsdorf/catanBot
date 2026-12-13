"""Stage the route denial on the released defense runtime."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
from install_snake_runtime import edit

def install(pages,source):
    copy2(source.with_name("planning_certified_finish.py"),pages/"runtime"/"planning_certified_finish.py")
    for name in ("planning_extended_finish.py","planning_robber_pressure.py"):
        copy2(source.with_name(name),pages/"runtime"/name)
    copy2(source,pages/"runtime"/"planning_route_denial.py")
    edit(pages/"game-worker.js",[
        ("'planning_trade_defense.py','browser_tensor.py'",
         "'planning_trade_defense.py','planning_certified_finish.py','planning_extended_finish.py','planning_robber_pressure.py','planning_route_denial.py','browser_tensor.py'")])
    for p in ("runtime/browser_game.py","tools/calibrate_opponents.py"):
        edit(pages/p,[("from planning_trade_defense import policy","from planning_route_denial import policy")])

if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    a=p.parse_args()
    install(a.pages,a.source)
