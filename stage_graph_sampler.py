"""Create a scoped, pinned graph-sampler fix in a staged runtime only."""
import argparse
from hashlib import sha256
from pathlib import Path
import difflib

PIN="286179b350b78478a95fd90f1bb130e42a0ba7c03f1e714104173359a7b1e9d5"
OLD='''def multinomial(probs, n, *, generator):
    if n != 1: raise ValueError("Only one sample is supported")
    return Tensor(generator.random.choices(range(len(probs)), weights=probs, k=1), np.int64)
'''
NEW='''def multinomial(probs, n, *, generator):
    if n != 1: raise ValueError("Only one sample is supported")
    # Keep weighted draws on strictly positive indices. Accumulating NumPy
    # float32 scalars in random.choices can round a near-one draw onto padding.
    indices, weights = [], []
    for i, p in enumerate(probs):
        w = float(p)
        if not np.isfinite(w) or w < 0.0:
            raise ValueError("Invalid sampling probability")
        if w > 0.0:
            indices.append(i)
            weights.append(w)
    if not indices:
        raise ValueError("No positive sampling probability")
    return Tensor(generator.random.choices(indices, weights=weights, k=1), np.int64)
'''


def patched(raw):
    if sha256(raw).hexdigest()!=PIN:
        raise ValueError("Browser tensor no longer matches the reviewed baseline")
    s=raw.decode()
    if s.count(OLD)!=1:
        raise ValueError("Sampler layout mismatch")
    return s.replace(OLD,NEW).encode()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--staged",type=Path,required=True)
    p.add_argument("--patch",type=Path)
    a=p.parse_args()
    if a.source.resolve()==a.staged.resolve():
        raise ValueError("A separate staged target is required")
    raw=a.source.read_bytes()
    updated=patched(raw)
    a.staged.write_bytes(updated)
    if a.patch:
        path="docs/runtime/browser_tensor.py"
        a.patch.write_text("".join(difflib.unified_diff(raw.decode().splitlines(keepends=True),
            updated.decode().splitlines(keepends=True),fromfile="a/"+path,tofile="b/"+path)))
    print(sha256(updated).hexdigest())

if __name__=="__main__":
    main()
