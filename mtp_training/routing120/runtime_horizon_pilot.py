#!/usr/bin/env python3
"""Measure a frozen SSD-L with learned presence and time-to-next-use heads."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dati.bulk import records
from routing120.data import frequency
from routing120.models import Forecaster


EDGES = (0, 8, 32, 64, 90, 120, 160, 256, 384, 512)
SPLITS = ("train", "val", "test")
LAYERS = 40
EXPERTS = 256
KNOWN_BUCKETS = 4096
PREFILL_DTYPE = np.dtype([
    ("position", "<u4"), ("token", "<i4"), ("routes", "u1", (LAYERS, 8))
])


def prefill_records(path):
    data = path.read_bytes()
    if data[:8] != b"DS4PF01\n" or (len(data)-8) % PREFILL_DTYPE.itemsize:
        raise ValueError(f"{path}: invalid DS4PF01 route trace")
    rows = np.frombuffer(data, dtype=PREFILL_DTYPE, offset=8)
    if not len(rows) or np.any(rows["position"] != np.arange(len(rows))) or np.any(rows["token"] < 0):
        raise ValueError(f"{path}: prefill trace must be one contiguous session starting at zero")
    if np.any(np.diff(np.sort(rows["routes"],axis=-1),axis=-1) == 0):
        raise ValueError(f"{path}: a route contains duplicate expert IDs")
    return rows


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class HorizonHeads(nn.Module):
    def __init__(self, feature_size, bank, use_state, use_tokens):
        super().__init__()
        self.register_buffer("bank", bank.detach().clone())
        self.state = nn.Linear(feature_size, 48, bias=False) if use_state else None
        self.tokens = nn.Embedding(KNOWN_BUCKETS, 48, padding_idx=0) if use_tokens else None
        self.window = nn.Embedding(len(EDGES) - 1, 48)
        self.combine = nn.Sequential(nn.LayerNorm(48), nn.SiLU())
        out = LAYERS * bank.shape[-1]
        self.presence = nn.Linear(48, out)
        self.next_use = nn.Linear(48, out)
        for head in (self.presence,self.next_use):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, state, tokens, prior):
        state_signal = self.state(state)[:, None] if self.state is not None else 0
        hidden = self.window.weight[None] + state_signal
        if self.tokens is not None:
            present = (tokens != 0).sum(-1, keepdim=True).clamp_min(1)
            hidden = hidden + self.tokens(tokens).sum(-2) / present
        hidden = self.combine(hidden.expand(len(state), -1, -1))
        shape = (len(state), len(EDGES) - 1, LAYERS, self.bank.shape[-1])

        def score(project):
            query = project(hidden).reshape(shape)
            return prior + torch.einsum("bwlr,ler->bwle", query, self.bank) / math.sqrt(self.bank.shape[-1])

        return score(self.presence), score(self.next_use)


def select_sequences(shards, dataset, split, limit, seed, excluded):
    rng = np.random.default_rng(seed)
    candidates = []
    for shard in shards:
        if shard["split"] != split:
            continue
        for index, seq in enumerate(shard["sequences"]):
            if (seq["rows"] >= 201 + EDGES[-1] and seq["used"] >= 201 and
                seq["hash"] not in excluded):
                candidates.append((shard["file"], index, seq))
    if len(candidates) < limit:
        raise ValueError(f"{split} has only {len(candidates)} long sequences")
    chosen = {}
    for pick in rng.choice(len(candidates), size=limit, replace=False):
        name, index, seq = candidates[pick]
        chosen.setdefault(name, {})[index] = seq
    for name, selection in sorted(chosen.items()):
        stop = max(selection)
        for i, record in enumerate(records(dataset / name)):
            if i in selection:
                yield selection[i], record
            if i == stop:
                break


def select_prefill_sequences(manifest_path,split,limit,seed,excluded):
    paths = json.loads(manifest_path.read_text())[split]
    rng = np.random.default_rng(seed)
    selected = 0
    for i in rng.permutation(len(paths)):
        path = manifest_path.parent / paths[i]
        rows = prefill_records(path)
        if len(rows) < 201 + EDGES[-1]:
            continue
        token_hash = hashlib.sha256(rows["token"].tobytes()).hexdigest()
        if token_hash in excluded:
            continue
        metadata = {"id":paths[i],"hash":token_hash,"answer_hash":sha(path)}
        features = np.zeros((201,4,2048),dtype=np.float16)
        depth = np.zeros(201,dtype=np.int32)
        yield metadata, (rows["token"],rows["routes"],None,None,features,depth)
        selected += 1
        if selected == limit:
            return
    raise ValueError(f"{split} has only {selected} qualifying prefill trace files")


def make_known_tokens(ids):
    padding = max(b-a for a,b in zip(EDGES, EDGES[1:]))
    known = np.zeros((len(EDGES)-1, padding), dtype=np.int64)
    for i, (start, end) in enumerate(zip(EDGES, EDGES[1:])):
        known[i, :end-start] = 1 + ids[start:end] % (KNOWN_BUCKETS - 1)
    return known


@torch.inference_mode()
def prepare(model, compact_encode, shard_data, model_hash, seq_seen):
    bank = ("hash", "answer_hash")
    rows = []
    provenance = []
    index = torch.arange(201)[None]
    horizons = torch.arange(1, 121)[None]
    for seq, (tokens, routes, _, _, features, depth) in shard_data:
        for field in bank:
            key = field, seq[field]
            if key in seq_seen:
                raise ValueError(f"duplicate sequence fingerprint across sample: {field}")
            seq_seen.add(key)
        provenance.append({"id":seq["id"], "hash":seq["hash"], "answer_hash":seq["answer_hash"]})
        hist = torch.tensor(routes[:201], dtype=torch.long)
        visible = torch.ones((1,201), dtype=torch.bool)
        selected_features = torch.zeros((51,4,2048),dtype=torch.float32)
        selected_features[:,0] = torch.from_numpy(features[150:201,0].copy()).float()
        selected_depth = torch.from_numpy(depth[150:201].copy()).long().clamp_max(1)
        counts, latest = frequency(hist, index, visible)
        state, base, recency = compact_encode(
            model, hist, visible, selected_features, selected_depth, counts, latest
        )
        per_token = model.predict((state,base,recency), horizons, 120)[0].softmax(-1)
        mamba_tail = per_token[80:].mean(0)
        per_token = torch.cat((per_token, mamba_tail.expand(EDGES[-1]-120,-1,-1)))
        ssd_presence = torch.stack([
            -torch.expm1(8 * torch.log1p(-per_token[a:b].clamp_max(1-1e-6)).sum(0))
            for a,b in zip(EDGES,EDGES[1:])
        ])
        ssd_prior = torch.logit(ssd_presence.clamp(1e-6,1-1e-6))
        empirical = base[0].softmax(-1)
        lengths = torch.tensor(np.diff(EDGES), dtype=torch.float32)[:,None,None]
        # Prior for at least one of the eight selections in this window.
        no_use = torch.log1p(-empirical.clamp_max(1-1e-6)) * (8*lengths)
        window_logit = torch.logit((-torch.expm1(no_use)).clamp(1e-6,1-1e-6))
        outcomes = np.zeros((len(EDGES)-1,LAYERS,EXPERTS), dtype=np.int16)
        target = routes[201:201+EDGES[-1]]
        layers = np.arange(LAYERS)[None,:,None]
        for j,(start,end) in enumerate(zip(EDGES,EDGES[1:])):
            np.add.at(outcomes[j],(layers,target[start:end]),1)
        future_ids = make_known_tokens(tokens[201:201+EDGES[-1]])
        rows.append((state[0,-1], torch.from_numpy(future_ids), window_logit,
                     torch.from_numpy(outcomes), empirical, mamba_tail, ssd_prior))
    if not rows:
        raise ValueError("empty sample")
    # Detached copies are ordinary tensors, suitable for autograd inputs.
    batch = [torch.stack(items).detach() for items in zip(*rows)]
    return batch, {"ssd_l_sha256":model_hash, "sequences":provenance}


def loss_for(presence, hazard, counts):
    event = counts > 0
    target = event.float()
    survived = F.pad((event.cumsum(1)[:,:-1] == 0), (0,0,0,0,1,0), value=True)
    bce = F.binary_cross_entropy_with_logits(presence, target)
    terms = F.binary_cross_entropy_with_logits(hazard, target, reduction="none")
    return bce + (terms*survived).sum()/survived.sum().clamp_min(1)


def recall(score, counts):
    indices = score.topk(90, dim=-1).indices
    results = counts.gather(-1, indices)
    totals = counts.sum(dim=(0,2,3))
    return {str(k): (100*results[...,:k].sum(dim=(0,2,3))/totals).tolist() for k in (32,64,90)}


def train_head(bank, train, val, has_state, has_known_tokens, epochs, seed):
    torch.manual_seed(seed)
    model = HorizonHeads(train[0].shape[-1], bank, has_state, has_known_tokens)
    optim = torch.optim.AdamW(model.parameters(),lr=0.003)
    sequence_rng = torch.Generator().manual_seed(seed)
    model.eval()
    with torch.no_grad():
        validation = float(loss_for(*model(*val[:3]),val[3]))
    best = validation,{k:v.detach().clone() for k,v in model.state_dict().items()}
    for _ in range(epochs):
        model.train()
        for ids in torch.randperm(len(train[0]),generator=sequence_rng).split(8):
            state, tokens, prior, counts = (t[ids] for t in train[:4])
            loss = loss_for(*model(state,tokens,prior),counts)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        model.eval()
        with torch.no_grad():
            validation = float(loss_for(*model(*val[:3]),val[3]))
        if validation < best[0]:
            best = validation,{k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best[1])
    return model,best[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    input_source = parser.add_mutually_exclusive_group(required=True)
    input_source.add_argument("--dataset",type=Path)
    input_source.add_argument("--prefill-manifest",type=Path,
                              help="JSON with train, val and test lists of separate DS4PF01 documents")
    parser.add_argument("--ssd-l",type=Path,required=True)
    parser.add_argument("--inference-root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=35)
    parser.add_argument("--sizes",type=int,nargs=3,default=(160,48,64))
    parser.add_argument("--epochs",type=int,default=6)
    parser.add_argument("--exclude-test-report",type=Path)
    args = parser.parse_args()
    if min(*args.sizes,args.epochs) <= 0:
        parser.error("sample sizes and epochs must be positive")
    args.output.mkdir()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    sys.path.insert(0,str(args.inference_root/"tools"))
    from qwen4_mamba_gpu_bench import compact_encode

    checkpoint_hash = sha(args.ssd_l)
    checkpoint = torch.load(args.ssd_l,map_location="cpu",weights_only=True)
    frozen = Forecaster(checkpoint["config"]).eval()
    frozen.load_state_dict(checkpoint["model"])
    manifest_path = args.prefill_manifest or args.dataset/"manifest.json"
    manifest = json.loads(manifest_path.read_text())
    identities = set()
    batches, data_notes = {}, {}
    excluded = set()
    if args.exclude_test_report:
        previous = json.loads(args.exclude_test_report.read_text())
        excluded = {item["hash"] for item in previous["sample"]["test"]["sequences"]}
    for split,size in zip(SPLITS,args.sizes):
        test_exclusions = excluded if split == "test" else set()
        if args.prefill_manifest:
            samples = select_prefill_sequences(manifest_path,split,size,args.seed,test_exclusions)
        else:
            samples = select_sequences(manifest["shards"],args.dataset,split,size,args.seed,test_exclusions)
        packed,data_notes[split] = prepare(frozen,compact_encode,samples,checkpoint_hash,identities)
        batches[split] = [t.clone() for t in packed]
        print(split,size,flush=True)
    test = batches["test"]
    _, _, _, counts, classical_prior, persistence, ssd_prior = test
    shape = counts.shape
    results = {"classical":recall(classical_prior[:,None].expand(shape),counts),
               "ssd_l_tail":recall(persistence[:,None].expand(shape),counts),
               "ssd_l_windows":recall(ssd_prior,counts)}
    bank = frozen.table.weight.view(LAYERS,EXPERTS,-1)
    for label,has_state,has_tokens,use_ssd_prior in (
        ("tokens_only",False,True,False),
        ("ssd_l_heads",True,False,True),
        ("ssd_l_and_tokens",True,True,True)
    ):
        def inputs(batch):
            state,tokens,prior,counts,*_ = batch
            return state,tokens,batch[-1] if use_ssd_prior else prior,counts

        model,val_loss = train_head(bank,inputs(batches["train"]),inputs(batches["val"]),
                                    has_state,has_tokens,args.epochs,args.seed)
        with torch.no_grad():
            presence,hazard = model(*inputs(test)[:3])
            chance = hazard.sigmoid()
            survival = F.pad((1-chance).cumprod(1)[:,:-1], (0,0,0,0,1,0),value=1)
        results[label] = {"presence":recall(presence,counts),
                          "next_use":recall(chance*survival,counts), "validation_loss":val_loss}
        torch.save({"weights":model.state_dict(),"ssd_l_sha256":checkpoint_hash,
                    "bank_shape":list(bank.shape),"state":has_state,"known_tokens":has_tokens,
                    "ssd_l_prior":use_ssd_prior,
                    "horizons":EDGES,"state_width":test[0].shape[-1]},args.output/f"{label}.pt")
        print(label, val_loss,flush=True)
    report = {"edges":EDGES,"seed":args.seed,"epochs":args.epochs,"dataset_sha256":sha(manifest_path),
              "ssd_l_sha256":checkpoint_hash,
              "forecaster_sha256":sha(Path(sys.modules[Forecaster.__module__].__file__)),
              "encoder_sha256":sha(args.inference_root/"tools"/"qwen4_mamba_gpu_bench.py"),
              "pilot_source_sha256":sha(Path(__file__)),
              "input_format":"DS4PF01" if args.prefill_manifest else "DS4BULK1",
              "excluded_test_examples":len(excluded),"sample":data_notes,"results":results}
    (args.output/"report.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
