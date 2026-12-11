"""Stage the starting-road forecast policy on a released Card Timing runtime."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
from install_snake_runtime import edit

def install(pages,source):
    copy2(source,pages/"runtime"/"planning_launch_road.py")
    edit(pages/"game-worker.js",[
        ("'planning_snake_cards.py','browser_tensor.py'",
         "'planning_snake_cards.py','planning_launch_road.py','browser_tensor.py'")])
    for p in ("runtime/browser_game.py","tools/calibrate_opponents.py"):
        edit(pages/p,[("from planning_snake_cards import policy","from planning_launch_road import policy")])

if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    a=p.parse_args()
    install(a.pages,a.source)
