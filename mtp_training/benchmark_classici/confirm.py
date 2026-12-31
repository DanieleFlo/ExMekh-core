from bench import *
import ctypes as C
from chosen import full_scores
from classico import classic_top16
fn=C.CDLL("./count.so").accumulate_hits
fn.argtypes=[C.c_int]+[C.c_void_p]*4
fn.restype=None
torch.set_num_threads(2)

def run():
    selection=json.load(open("selection-0.json"))
    name=selection["ranking"][0]
    print("locked winner",name,flush=True)
    offset=0
    start=time.monotonic()
    results=[]
    for i,n in enumerate(lengths):
        a=offset
        offset+=n
        r,w=ids[a:offset],weight[a:offset]
        origin=n-40
        row=dict(seq=i,dev=i in selection["sequences"],domain=domains[i],origins=int(origin),hits={})
        for method,s in full_scores(r[:origin],w[:origin],P):
            top=s.topk(32).indices.byte().contiguous()
            sizes=torch.zeros(120,dtype=torch.long)
            counts=torch.zeros(3,120,dtype=torch.long)
            fn(origin,r.data_ptr(),top.data_ptr(),counts.data_ptr(),sizes.data_ptr())
            row["hits"][method]=counts.tolist()
            assert sizes[0]==origin*320 and sizes[-1]==max(0,origin-80)*320
        row["sizes"]=sizes.tolist()
        results.append(row)
        if i%50==0:
            print(i,round(time.monotonic()-start,1),flush=True)
    Path("confirmation.json").write_text(json.dumps(results))
    for mode in ("confirm","all"):
        data=[r for r in results if not r["dev"] or mode=="all"]
        ns=torch.tensor([r["sizes"] for r in data]).sum(0)
        print(mode,len(data),ns[0].item()//320)
        for key in data[0]["hits"]:
            stats=metrics(torch.tensor([r["hits"][key] for r in data]).sum(0),ns)
            print(key,stats["score"],stats["r20_30"])
if __name__=="__main__":run()
