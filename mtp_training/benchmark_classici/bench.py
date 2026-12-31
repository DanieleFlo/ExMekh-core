"""CPU replay of the immutable Q8 validation snapshot. No test observations."""
import argparse, json, time, math, hashlib
import numpy as np
import torch
from pathlib import Path
from routing120.metrics import BANDS

torch.set_num_threads(2)
P = torch.from_numpy(np.load("prior.npy"))
raw = np.load("routes.npz")
ids = torch.from_numpy(raw["ids"])
weight = torch.from_numpy(raw["weight"])
lengths,domains,keys = raw["lengths"],raw["domain"],raw["key"]
KS = (8,16,32)
OFFSET = torch.arange(256)
def policies(r,w,t,which=None):
    # Histories are grouped by response. Never look beyond the current token t.
    delta = t[:,None]-torch.arange(len(r))
    past = delta>=0
    nonnegative = delta.clamp_min(0)
    x = torch.zeros(len(r),40,256).scatter_(2,r.long(),1.)
    hot = x.flatten(1)
    def mix(coeff):
        return (coeff.float() @ hot).reshape(-1,40,256)
    def freq(n):
        return mix(past & (delta<n))
    latest = (x*torch.arange(1,len(x)+1)[:,None,None]).cummax(0).values[t]
    def lfu(count):
        return (count.int()*(len(x)+1)+latest.int())*256-OFFSET
    yield "LRU",latest.int()*256-OFFSET
    f32,f64,f128,f201 = map(freq,(32,64,128,201))
    yield "LFU32",lfu(f32)
    yield "LFU64",lfu(f64)
    yield "LFU128",lfu(f128)
    yield "LFU201",lfu(f201)
    yield "LFU-all",lfu(mix(past))
    yield "profile",P.expand(len(t),-1,-1)
    df = ((f64>0).sum(-1)-1).clamp_min(1)
    disc = ((2*f32-f64).square()/f64.clamp_min(1)).sum(-1)
    d = (disc-df).clamp_min(0).square()
    adaptive = torch.where(((t[:,None]<63)|(d>72*df))[:,:,None],f32,
                           torch.where((d>18*df)[:,:,None],f64,f128))
    yield "ExMekh-adaptive",lfu(adaptive)
    passes = t//4
    rounds = (passes[:,None]-torch.arange(len(r))//4).clamp_min(0)
    for decay in (.7,.95):
        score = mix(past * (decay**rounds))
        yield ("Strata" if decay==.7 else "NInfer"),score
        if decay==.95:
            yield "NInfer-profile",score+80*(decay**passes[:,None,None])*P
    for hl in (8,16,32,64,128,256):
        yield f"EWMA-{hl}",mix(past*torch.exp2(-nonnegative.float()/hl))
    weighted = torch.zeros_like(x).scatter_(2,r.long(),8*torch.nn.functional.normalize(w.float(),p=1,dim=-1))
    scope = past & (delta<=200)
    def gate(coeff):
        return (coeff.float() @ weighted.flatten(1)).view(-1,40,256)
    yield "gate-201",gate(scope)
    for hl in (32,64,128,256,0):
        kernel = scope*torch.exp2(-nonnegative.float()/hl) if hl else scope.float()
        rawscore = mix(kernel)
        weightedscore = gate(kernel)
        for pseudo in (4,16,32,64):
            yield f"EB-{hl}-{pseudo}",rawscore+pseudo*P
        # The geometric mixture of counts and gate mass is a heuristic.
        yield f"gate-mix-{hl}",.75*rawscore+.25*weightedscore+16*P
        for fast in (.5,2.0):
            short = scope*torch.exp2(-nonnegative.float()/4)
            yield f"mix-{hl}-{fast}",rawscore+fast*mix(short)+16*P
    # Short term and long tail on the complete causal prefix.
    for hl in (64,128,256):
        slow = mix(past*torch.exp2(-nonnegative.float()/hl))
        for pseudo in (8,16,32):
            yield f"full-{hl}-{pseudo}",slow+pseudo*P

def recall(s,y,valid):
    top=s.topk(32).indices
    rank=torch.full(s.shape,255,dtype=torch.uint8)
    rank.scatter_(2,top,torch.arange(1,33,dtype=torch.uint8).expand_as(top))
    hits=rank.gather(2,y)
    return torch.stack([(hits<=k).reshape(len(y),40,120,8).sum((1,3)) for k in KS])*valid

def metrics(sums,sizes):
    r=sums.double()/sizes
    v=torch.stack([r[:,a-1:b].mean(-1) for a,b in BANDS],-1)
    return dict(score=v.mean().item(),r20_30=r[:,19:30].mean(-1).tolist(),r1_40=r[:,:40].mean(-1).tolist(),
                bands=v.tolist(),recall=r.tolist())

def bench(part,step):
    start=time.monotonic()
    hits={}
    sizes=torch.zeros(120,dtype=torch.long)
    count=0
    selected=[]
    offset=0
    for i,n in enumerate(lengths):
        a=offset
        offset+=n
        key=int(keys[i][:8],16)
        if key%2!=part: continue
        r,w=ids[a:offset],weight[a:offset]
        t=torch.arange((key//2)%step,n-40,step)
        fut=t[:,None]+torch.arange(1,121)
        valid=fut<n
        y=r[fut.clamp(max=n-1)].transpose(1,2).reshape(len(t),40,-1).long()
        sizes+=valid.sum(0)*320
        for name,s in policies(r,w,t):
            if name not in hits: hits[name]=torch.zeros(3,120,dtype=torch.long)
            hits[name]+=recall(s,y,valid).sum(1)
        count+=len(t)
        selected.append(i)
        if len(selected)%30==1: print(len(selected),count,round(time.monotonic()-start,1),flush=True)
    stats={k:metrics(h,sizes) for k,h in hits.items()}
    ranked=sorted(stats,key=lambda k:-stats[k]["score"])
    Path(f"selection-{part}.json").write_text(json.dumps(dict(count=count,sequences=selected,step=step,sizes=sizes.tolist(),stats=stats,ranking=ranked)))
    for k in ranked:
        print(k,round(stats[k]["score"]*100,4),[round(x*100,2) for x in stats[k]["r20_30"]])

if __name__=="__main__":
    bench(0,32)

