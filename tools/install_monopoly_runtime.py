"""Stage the Monopoly policy on a released Counteroffer runtime."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
from install_snake_runtime import edit

def install(pages,source):
    copy2(source,pages/"runtime"/"planning_monopoly.py")
    edit(pages/"game-worker.js",[
        ("'planning_counteroffer.py','browser_tensor.py'",
         "'planning_counteroffer.py','planning_monopoly.py','browser_tensor.py'")])
    for p in ("runtime/browser_game.py","tools/calibrate_opponents.py"):
        edit(pages/p,[("from planning_counteroffer import policy","from planning_monopoly import policy")])

if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    a=p.parse_args()
    install(a.pages,a.source)
