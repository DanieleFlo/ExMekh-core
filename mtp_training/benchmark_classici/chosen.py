import torch

def full_scores(ids,weight,prior):
    # Independent reference, double precision prefix transform, one response per call.
    n=len(ids)
    t=torch.arange(n,dtype=torch.float64)
    x=torch.zeros(n,40,256).scatter_(2,ids.long(),1.)
    def filtered(scale,length=201):
        prefix=(x*scale[:,None,None]).cumsum(0)
        if length and len(prefix)>length:
            prefix[length:]=prefix[length:]-prefix[:-length]
        return (prefix/scale[:,None,None]).float()
    fast=filtered(torch.exp2(t/4))
    yield "mix-64-2.0",filtered(torch.exp2(t/64))+2*fast+16*prior
    yield "mix-32-0.5",filtered(torch.exp2(t/32))+.5*fast+16*prior
    yield "NInfer",filtered(.95**(-(t//4)),None)
    latest=(x*(t.float()+1)[:,None,None]).cummax(0).values
    counts=filtered(torch.ones_like(t),128)
    yield "LFU128",(counts.int()*(n+1)+latest.int())*256-torch.arange(256)

