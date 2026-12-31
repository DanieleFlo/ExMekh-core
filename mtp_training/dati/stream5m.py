"""Streaming DS4BULK1 batches. No 5M x 40 x 256 array on the host."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import math
import random

import numpy as np
import torch

from .bulk import records


def read_block(path,shard):
    groups=[]
    pending=[]
    count=0
    for meta,(_,routes,_,_,g,depth) in zip(shard["sequences"],records(path,buffered=True),strict=True):
        if len(g)!=meta["used"] or len(routes)!=meta["rows"]:
            raise ValueError(f"{path}: broken index")
        if not len(g):
            continue
        if count+len(g)>8192:
            groups.append(pending)
            pending=[]
            count=0
        pending.append((g,depth,routes))
        count+=len(g)
    if pending:
        groups.append(pending)
    return groups


def block_sizes(shard):
    count=0
    for meta in shard["sequences"]:
        if count+meta["used"]>8192:
            yield count
            count=0
        count+=meta["used"]
    if count:
        yield count


def stream(root,shards,seed=None):
    order=list(shards)
    if seed is not None:
        random.Random(seed).shuffle(order)
    with ThreadPoolExecutor(1) as pool:
        future=None
        for i,shard in enumerate(order):
            if i==0:
                future=pool.submit(read_block,root/shard["file"],shard)
            groups=future.result()
            if i+1<len(order):
                nxt=order[i+1]
                future=pool.submit(read_block,root/nxt["file"],nxt)
            for block in groups:
                yield block


class Block:
    def __init__(self,group,device):
        def tensor(items):
            return torch.from_numpy(np.concatenate(items)).to(device)
        self.g,self.depth,self.route=map(tensor,zip(*group))
        offset=0
        anchors=[]
        starts=[]
        self.lengths=[]
        for g,depth,routes in group:
            self.lengths.append(len(g))
            local=np.arange(len(g),dtype=np.int64)
            anchors.append(local+offset)
            starts.append(np.maximum(0,local-127)+offset)
            offset+=len(routes)
        self.anchors=tensor(anchors)
        left=tensor(starts)
        # A global prefix sum over the slab. Subtract the prefix at the
        # start of this sequence or the last 128 rows, whichever is later.
        hist=torch.zeros((offset+1,40,256),dtype=torch.uint8,device=device)
        hist[1:].scatter_(2,self.route.long(),1)
        prefix=torch.cumsum(hist,0,dtype=torch.int32)
        self.counts=(prefix[self.anchors+1]-prefix[left]).to(torch.uint8)

    def batch(self,idx,h):
        return (self.g[idx].float(),self.depth[idx],self.counts[idx].float(),
                self.route[self.anchors[idx,None]+h].long())


class Stream:
    def __init__(self,root,manifest,device):
        self.root=Path(root)
        self.device=device
        self.shards={s:[item for item in manifest["shards"] if item["split"]==s]
                     for s in ("train","val","test")}
        self.size={s:sum(sh["origins"] for sh in shards) for s,shards in self.shards.items()}

    def steps(self,batch):
        return sum(math.ceil(n/batch) for sh in self.shards["train"] for n in block_sizes(sh))

    def batches(self,split,batch,seed=None):
        for group in stream(self.root,self.shards[split],seed):
            block=Block(group,self.device)
            idx=(torch.randperm(len(block.g),device=self.device) if seed is not None else
                 torch.arange(len(block.g),device=self.device))
            for part in idx.split(batch):
                yield block,part
            del block

    def prior(self):
        freq=np.zeros((40,256),dtype=np.int64)
        layer=np.arange(40)*256
        for group in stream(self.root,self.shards["train"]):
            routes=np.concatenate([ids[:len(g)] for g,_,ids in group])
            freq+=np.bincount((routes+layer[None,:,None]).ravel(),minlength=10240).reshape(40,256)
        if not np.all(freq.sum(1)==self.size["train"]*8):
            raise ValueError("Invalid training prior")
        return torch.from_numpy(((freq+1)/(self.size["train"]+32)).astype("f")).to(self.device)
