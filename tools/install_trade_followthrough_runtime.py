"""Install the replay-trained retry and its bounded state-machine dependency."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
from install_snake_runtime import edit


def install(pages,source):
    copy2(source,pages/"runtime"/"planning_trade_followthrough.py")
    copy2(source.with_name("planning_trade_retry.py"),pages/"runtime"/"planning_trade_retry.py")
    edit(pages/"game-worker.js",[
        ("'planning_trade_premium.py','browser_tensor.py'",
         "'planning_trade_premium.py','planning_trade_retry.py','planning_trade_followthrough.py','browser_tensor.py'")])
    for p in ("runtime/browser_game.py","tools/calibrate_opponents.py"):
        edit(pages/p,[("from planning_trade_premium import policy","from planning_trade_followthrough import policy")])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--pages",required=True,type=Path)
    p.add_argument("--source",required=True,type=Path)
    a=p.parse_args()
    install(a.pages,a.source)
