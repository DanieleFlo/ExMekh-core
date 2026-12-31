from pathlib import Path
import numpy as np
import torch, json, hashlib, struct
from raccolta5m import DATA, ROOT
root=ROOT/"prove/3414265-e10"
def check(path,sha):
    with open(path,"rb") as f: assert hashlib.file_digest(f,"sha256").hexdigest()==sha
check(root/"manifest.json","16d36b51227620c0d909e471933bbe210eea20094c6e5a668914de83e5181cd8")
check(root/"best.pt","3e80bf4365856e68be52e10740116c90bc789a9cf77762279bd698910d9de074")
m=json.load(open(root/"manifest.json"))
prior=torch.load(root/"best.pt",map_location="cpu",weights_only=True)["model"]["base"].numpy()
assert np.allclose(prior.sum(-1),8)
np.save("prior.npy",prior)
rows=[]
for sh in m["shards"]:
    if sh["split"]!="val": continue
    path=DATA/sh["file"]
    with path.open("rb") as f:
        assert f.read(8)==b"DS4BULK1"
        for meta in sh["sequences"]:
            n,=struct.unpack("<I",f.read(4))
            assert n==meta["rows"] and n==meta["used"]+40
            f.seek(4*n,1)
            ids=np.fromfile(f,"u1",n*320).reshape(n,40,8)
            weights=np.fromfile(f,"<f2",n*320).reshape(n,40,8)
            f.seek((16+4*2048*2)*(n-40),1)
            rows.append((ids,weights,meta["domain"],meta["hash"]))
        assert f.tell()==sh["bytes"]
    print(len(rows),path.name)
assert len(rows)==624
np.savez("routes.npz",ids=np.concatenate([r[0] for r in rows]),weight=np.concatenate([r[1] for r in rows]),
         lengths=[len(r[0]) for r in rows],domain=[r[2] for r in rows],key=[r[3] for r in rows])
print("ready")
