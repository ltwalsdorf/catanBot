"""Stage the opening cashflow on the released defense runtime."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
from install_snake_runtime import edit

def install(pages,source):
    copy2(source,pages/"runtime"/"planning_opening_cashflow.py")
    edit(pages/"game-worker.js",[
        ("'planning_trade_defense.py','browser_tensor.py'",
         "'planning_trade_defense.py','planning_opening_cashflow.py','browser_tensor.py'")])
    for p in ("runtime/browser_game.py","tools/calibrate_opponents.py"):
        edit(pages/p,[("from planning_trade_defense import policy","from planning_opening_cashflow import policy")])

if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    a=p.parse_args()
    install(a.pages,a.source)
