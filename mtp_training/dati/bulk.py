"""DS4BULK1 reader. FP16 states and confirmed routes are stored only once."""
from pathlib import Path
import struct
import numpy as np


def records(path, check=False, buffered=False):
    raw = np.fromfile(path,dtype="u1") if buffered else np.memmap(path,mode="r",dtype="u1")
    if raw[:8].tobytes()!=b"DS4BULK1":
        raise ValueError(f"{path}: bad magic")
    offset = 8

    def take(dtype,shape):
        nonlocal offset
        a = np.ndarray(shape,dtype=dtype,buffer=raw,offset=offset)
        offset += a.nbytes
        return a

    while offset<len(raw):
        rows, = struct.unpack_from("<I",raw,offset)
        offset += 4
        if rows and not 41<=rows<=1064:
            raise ValueError("Invalid row count")
        n=max(0,rows-40)
        tokens=take("<i4",(rows,))
        routes=take("u1",(rows,40,8))
        weights=take("<f2",(rows,40,8))
        draft=take("<i4",(n,4))
        g=take("<f2",(n,4,2048))
        depth=(draft>=0).sum(axis=1).astype(np.int32)
        if check and n:
            if (np.any(tokens<0) or not np.isfinite(weights).all() or np.any(weights<0)
                    or np.any(weights.sum(axis=-1,dtype=np.float32)<=0)
                    or np.any(np.diff(np.sort(routes,axis=-1),axis=-1)==0)):
                raise ValueError(f"{path}: invalid confirmed routes")
            valid=np.arange(4)[None,:]<depth[:,None]
            if ((depth<1).any() or not np.array_equal(valid,draft>=0)
                    or not np.isfinite(g).all() or np.any(g[~valid])
                    or np.any(~np.any(g[valid],axis=-1))):
                raise ValueError(f"{path}: invalid drafts or features")
        yield tokens,routes,weights,draft,g,depth
