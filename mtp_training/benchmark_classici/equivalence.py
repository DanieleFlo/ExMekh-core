from bench import *
from chosen import full_scores
from routing120.reference import score
torch.set_num_threads(1)
offset=0
sets={k:0 for k in KS}
denom=0
worst=0
for i,n in enumerate(lengths):
    a=offset
    offset+=n
    if i%31: continue
    r=ids[a:a+n-40].long()
    t=torch.arange(0,len(r),31)
    expected=next(full_scores(r,None,P))[1][t]
    indexes=t[:,None]-torch.arange(200,-1,-1)
    actual=score(r,indexes.clamp_min(0),indexes>=0,P)
    worst=max(worst,(expected-actual).abs().max().item())
    for k in KS:
        def top(x): return x.topk(k).indices.sort(-1).values
        sets[k]+=int((top(expected)!=top(actual)).any(-1).sum())
    denom+=len(t)*40
print(denom,sets,"max score error",worst)

