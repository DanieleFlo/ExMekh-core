"""Report selection and the independently held-out response comparison."""
import json,csv,hashlib
from pathlib import Path
import numpy as np
from routing120.metrics import BANDS
from routing120.reference import NAME
from raccolta5m import ROOT
out=Path("routing120")
archive=ROOT/"prove/3414265-e10"
dev=json.load(open("selection-0.json"))
rows=json.load(open("confirmation.json"))
keys=list(rows[0]["hits"])
assert len(rows)==624 and dev["ranking"][0]==keys[0]==NAME
assert sum(r["origins"] for r in rows)==351817
assert len(set(r["seq"] for r in rows))==len(rows)
assert all((r["seq"] in dev["sequences"])==r["dev"] for r in rows)
def convert(recall):
    return {"score":float(np.mean([recall[:,a-1:b].mean() for a,b in BANDS])),
            "r20_30":recall[:,19:30].mean(1).tolist(),
            "r1_40":recall[:,:40].mean(1).tolist(),
            "bands":[recall[:,a-1:b].mean(1).tolist() for a,b in BANDS],
            "recall":recall.tolist()}
def summary(rows,ci=False):
    denom=np.array([r["sizes"] for r in rows],dtype=float)
    a={k:np.array([r["hits"][k] for r in rows],dtype=float) for k in keys}
    total=denom.sum(0)
    stats={k:convert(a[k].sum(0)/total) for k in keys}
    result=dict(origins=int(total[0]//320),sequences=len(rows),last=int(total[-1]//320),stats=stats)
    if ci:
        # Paired resampling by response. Never treat overlapping anchors as IID.
        rng=np.random.default_rng(20261214)
        samples=rng.multinomial(len(rows),np.ones(len(rows))/len(rows),size=2000).astype(float)
        sizes=samples@denom
        if sizes.min()<=0: raise ValueError("Invalid bootstrap")
        for k in keys[1:]:
            delta=(samples@(a[NAME]-a[k]).mean(1))/sizes
            diff=np.stack([delta[:,i-1:j].mean(-1) for i,j in BANDS]).mean(0)
            stats[k]["delta_ci_pp"]=np.quantile(diff*100,[.025,.975]).tolist()
    return result

held=[r for r in rows if not r["dev"]]
report=dict(locked=NAME,validation=summary(rows),confirm=summary(held,True),
            domains={d:summary([r for r in held if r["domain"]==d]) for d in ("chat","code","math")})
for key in ["confirm","validation"]:
    print(key,report[key]["origins"],report[key]["sequences"])
    for k,item in report[key]["stats"].items():
        print(k,round(item["score"]*100,4),[round(x*100,4) for x in item["r20_30"]],item.get("delta_ci_pp"))
old=json.load(open(archive/"classic.json"))
for j,k in enumerate([8,16,32]):
    ref=report["validation"]["stats"]["LFU128"]["recall"][j][:40]
    np.testing.assert_allclose(ref,old[f"model@{k}"]["per_horizon"],atol=1e-14,rtol=0)
print("LFU128 snapshot matches 3 x 40")
for domain,v in report["domains"].items():
    print(domain,{k:round(x["score"]*100,4) for k,x in v["stats"].items()})
print("sha256",hashlib.sha256((archive/"manifest.json").read_bytes()).hexdigest())
(out/"classic_q8.json").write_text(json.dumps(report,indent=2))
with (out/"candidates.csv").open("w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["method","panel_score","r8_20_30","r16_20_30","r32_20_30"])
    for name in dev["ranking"]:
        r=dev["stats"][name]
        w.writerow([name,r["score"],*r["r20_30"]])

