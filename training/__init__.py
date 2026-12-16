"""Organized offline experiments. The browser runtime does not import this package."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
GROUPS = ("jobs", "policies", "evaluation", "tests")
# Historical experiment modules use sibling imports. Register their directories
# only when the training package is invoked; leave simulator and browser imports alone.
for group in GROUPS:
    path = str(ROOT / "training" / group)
    if path not in sys.path:
        sys.path.append(path)


def source(name):
    """Resolve an old basename when staging an experiment's Python runtime."""
    p = Path(name)
    if p.is_absolute() or p.is_file() or p.name != str(p):
        return p
    for group in GROUPS:
        candidate = ROOT / "training" / group / p
        if candidate.is_file():
            return candidate
    return p
