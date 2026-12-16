"""Run a training or evaluation module by its basename from the repository root."""
import argparse
import re
import runpy
import sys

from training import source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", help="e.g. train_first_port_road")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    if not re.fullmatch(r"[a-z][a-z0-9_]*", options.module):
        parser.error("expected a training module basename without .py")
    p = source(options.module + ".py")
    if not p.is_file() or "training" not in p.parts:
        parser.error(f"unknown training module: {options.module}")
    sys.argv = [str(p), *options.args]
    runpy.run_path(str(p), run_name="__main__")


if __name__ == "__main__":
    main()
