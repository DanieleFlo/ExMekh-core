import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from dati.bulk import records
from dati.stream5m import Stream, Block
from dati.tracce import lfu
from scala5m import CONFIG, OLD, read, candidates, grid_search, train_large
from test.test_lab import fixture


def write_fixture(path,index):
    n=12
    rows=n+40
    rng=np.random.default_rng(index)
    routes=(np.arange(8)[None,None,:]+rng.integers(0,248,(rows,40,1))).astype("u1")
    with path.open("wb") as file:
        file.write(b"DS4BULK1"+struct.pack("<I",rows))
        np.arange(rows,dtype="<i4").tofile(file)
        routes.tofile(file)
        np.full(routes.shape,1/8,"<f2").tofile(file)
        np.ones((n,4),"<i4").tofile(file)
        rng.normal(size=(n,4,2048)).astype("<f2").tofile(file)
    return dict(file=path.name,split=("train","val","test")[index],origins=n,
                sequences=[dict(used=n,rows=rows)])


class ScaleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_histories(self):
        group=[]
        rng=np.random.default_rng(42)
        for n in (170,80):
            r=(np.arange(8)+rng.integers(0,248,(n+40,40,1))).astype("u1")
            group.append((np.zeros((n,4,2048),dtype="f2"),np.ones(n,"i"),r))
        b=Block(group,"cpu")
        np.testing.assert_array_equal(b.counts.numpy(),
            np.concatenate([lfu(r,len(g)) for g,_,r in group]))
        y=b.batch(torch.tensor([169,170]),torch.tensor([1,40]))[3]
        np.testing.assert_array_equal(y[0],group[0][2][[170,209]])
        np.testing.assert_array_equal(y[1],group[1][2][[1,40]])

    def test_grid_to_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            shards=[write_fixture(root/f"{i}.m5",i) for i in range(3)]
            for sh in shards:
                list(records(root/sh["file"],check=True))
            corpus=Stream(root,dict(shards=shards),"cpu")
            bases=[r["candidate"] for r in read(OLD/"full"/"selected.json")[:3]]
            cfg=read(CONFIG)
            self.assertEqual(len({c["name"] for b in bases for c in candidates(b,cfg["grid"])}),36)
            cfg["small"].update(epochs=1,batch=10)
            cfg["large"].update(epochs=1,batch=6,val_batch=6,eval_batch=4)
            cfg["grid"]=dict(lr=[.001],dropout=[.3],schedule=["onecycle","cosine"])
            small=fixture()
            small.indices=lambda phase,split: torch.arange(10) if split=="train" else torch.arange(10,20)
            with patch("scala5m.status"):
                winners=grid_search(small,bases,cfg,root/"grid")
                self.assertEqual(len(winners),3)
                ranked=train_large(corpus,winners,cfg["large"],root/"full","mock")
            self.assertEqual(len(ranked),3)
            for x in ranked:
                d=root/"full"/x["candidate"]["name"]
                self.assertTrue((d/"best.pt").exists())
                self.assertEqual(len(read(d/"test.json")["model@8"]["per_horizon"]),40)
                self.assertFalse((d/"last.pt").exists())
