"""Build deterministic, deduplicated streams. Only user / first assistant pairs."""
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import urllib.request

import pyarrow.parquet as pq

REV = "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be"
REPO = "allenai/tulu-3-sft-mixture"
HASHES = {0:"41d4524345443ccca4202df2f01d84d84371afcde36f637178e0e2bcd14f79c7",
          3:"b9e312d1a0e777a3a64450cb89d2e28116ef96b4f85875157deddc811599be79"}
OLD = Path("/home/daniele/ds4/.test-tmp/qwen4-mep-20261208/dataset-mtp4/manifest.json")
ROOT = Path("/home/daniele/ds4/.test-tmp/mtp5m-20261213")


def fingerprint(text):
    return hashlib.sha256(re.sub(r"\s+"," ",text.strip().casefold()).encode()).hexdigest()


def prepare():
    root = ROOT/"sources"
    root.mkdir(exist_ok=True)
    records = {domain:[] for domain in ("chat","code","math")}
    seen = {s["hash"] for shard in json.loads(OLD.read_text())["shards"] for s in shard["sequences"]}
    answers = set()
    for part,digest in HASHES.items():
        name = f"tulu{part}.parquet"
        file = root/name
        cache = Path("/mnt/d/ExMekh-MTP5M/sources")/name
        if not file.exists():
            if cache.exists():
                shutil.copyfile(cache,file)
            else:
                url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/data/train-{part:05d}-of-00006.parquet"
                urllib.request.urlretrieve(url,file)
        with file.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
                raise ValueError(f"Bad checksum {name}")
        for batch in pq.ParquetFile(file).iter_batches(1024):
            for row in batch.to_pylist():
                source = row["source"]
                if "hard_coded" in source:
                    continue
                domain = "chat" if part==0 else "code" if "code" in source else "math"
                msgs = row["messages"]
                if len(msgs)<2 or msgs[0]["role"]!="user" or msgs[1]["role"]!="assistant":
                    continue
                p,a = [x["content"].strip() for x in msgs[:2]]
                if (len(p)<10 or len(p.encode())>1600 or len(a)<670 or len(a.encode())>24000
                    or "\x00" in p+a):
                    continue
                key,resp = fingerprint(p),fingerprint(a)
                if key in seen or resp in answers:
                    continue
                seen.add(key)
                answers.add(resp)
                bucket = int(hashlib.sha256(("35:"+key).encode()).hexdigest()[:8],16)%100
                split = "train" if bucket<80 else "val" if bucket<90 else "test"
                records[domain].append(dict(source=source,id=row["id"],hash=key,answer_hash=resp,
                                            domain=domain,split=split,prompt=p,answer=a))
    meta = dict(repo=REPO,revision=REV,license="ODC-BY; see upstream constituent terms",sha256=HASHES)
    for domain,items in records.items():
        random.Random("35:"+domain).shuffle(items)
        for split in ("train","val","test"):
            path = root/f"{split}-{domain}.jsonl"
            with path.open("w") as f:
                for r in items:
                    if r["split"]==split:
                        f.write(json.dumps(r,ensure_ascii=False)+"\n")
            with path.open("rb") as f:
                meta[path.name]=hashlib.file_digest(f,"sha256").hexdigest()
            print(path.name,sum(r["split"]==split for r in items),flush=True)
    (root/"provenance.json").write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    prepare()
