"""Portable, lossless float32 dataset corresponding to training input tensors."""
import gzip,io,json,lzma
import numpy as np
from board import NEIGHBORS

def pack(rows):
    state=[z for item in rows for z in item[4]]
    xx=np.asarray([z[1] for z in state],dtype=np.float32)
    aa=np.asarray([[list(a)+[0]*(3-len(a)) for a in z[2]] for z in state],dtype=np.float32)
    def index(z):
        constants,i=np.unique(z,return_inverse=True)
        dtype=np.uint8 if len(constants)<=256 else np.uint16
        return constants,i.reshape(z.shape).transpose(2,0,1).astype(dtype)
    ux,x=index(xx);ua,a=index(aa)
    meta=[[s,i,f,strict,[[z[0],*z[3:]] for z in series]] for s,i,f,strict,series in rows]
    buf=io.BytesIO()
    np.savez(buf,x=x,ux=ux,a=a,ua=ua)
    return (gzip.compress(json.dumps(meta,separators=(",",":")).encode(),mtime=0),
            lzma.compress(buf.getvalue(),preset=6))

def unpack(metadata,vectors):
    meta=json.loads(gzip.decompress(metadata))
    with np.load(io.BytesIO(lzma.decompress(vectors)),allow_pickle=False) as data:
        x=data["ux"][data["x"].transpose(1,2,0)].tolist()
        a=data["ua"][data["a"].transpose(1,2,0)].tolist()
    i=0
    out=[]
    for seed,board,focal,strict,series in meta:
        examples=[]
        for turn,*rest in series:
            examples.append([turn,x[i],[r[:len(n)] for r,n in zip(a[i],NEIGHBORS)],*rest])
            i+=1
        out.append([seed,board,focal,strict,examples])
    if i!=len(x) or i!=len(a):
        raise ValueError("Graph corpus count mismatch")
    return out
