"""Resume a Q8 bulk capture from the last checksum-verified shard."""
from pathlib import Path
import collections
import hashlib
import json
import os
import shutil
import struct
import subprocess
import time

from dati.bulk import records

ROOT = Path("/home/daniele/ds4/.test-tmp/mtp5m-20261213")
SOURCES = ROOT/"sources"
DATA = ROOT/"dataset-q8"
COLD = Path("/mnt/d/ExMekh-MTP5M/overflow")
MODEL = Path("/home/daniele/ds4/gguf/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf")
BINARY = ROOT/"build"/"ds4"
PROFILES = Path(__file__).resolve().parents[1]/"config"/"qwen4-35b-cuda-standard.env"
SHARES = {"chat":45,"code":35,"math":20}
SPLITS = {"train":80,"val":10,"test":10}
GOAL = 5_000_000
CHUNK = 1536
LIMIT = 1024


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def write(path,obj):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(obj,f,ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def gpu_idle():
    processes = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,process_name",
                                         "--format=csv,noheader"],text=True).strip()
    if processes or subprocess.run(["pgrep","-x","ds4-server"],capture_output=True).returncode==0:
        raise RuntimeError(f"GPU busy: {processes}")


def environment(prompt,output):
    env=os.environ.copy()
    for line in PROFILES.read_text().splitlines():
        if line.startswith("DS4_"):
            key,value=line.split("=",1)
            env[key]=value
    env.update(DS4_QWEN4_GPU="1",DS4_CUDA_QWEN4_KV_STREAMING="0",DS4_CUDA_QWEN4_KV_RESIDENT="4096",
               DS4_PREFILL_CHUNK=str(CHUNK),DS4_QWEN4_MEP_BULK="1",DS4_QWEN4_MEP_CHUNK=str(CHUNK),
               DS4_QWEN4_MEP_INPUT=str(prompt),DS4_QWEN4_MEP_OUT=str(output))
    for k in ("DS4_QWEN4_MTP_DRAFT_ROWS","DS4_QWEN4_MTP_DRAFT_HEAD","DS4_QWEN4_MEP4_OUT"):
        env.pop(k,None)
    return env


def run_binary(items,output):
    prompt=ROOT/"current.in"
    with prompt.open("wb") as f:
        for record in items:
            p,a = record["prompt"].encode(),record["answer"].encode()
            f.write(struct.pack("<III",len(p),len(a),record["limit"])+p+a)
    gpu_idle()
    command=[str(BINARY),"--cuda","-m",str(MODEL),"--no-mtp","--ctx","4096",
             "--prefill-chunk",str(CHUNK),"--first-token-test","-p","mep"]
    with (ROOT/"collector.log").open("a") as log:
        subprocess.run(command,env=environment(prompt,output),stdout=log,stderr=subprocess.STDOUT,check=True)
    prompt.unlink()


def source(split,domain,start):
    with (SOURCES/f"{split}-{domain}.jsonl").open() as f:
        for line in f:
            record=json.loads(line)
            # Favor long completions to amortize prompt setup on this GPU.
            if len(record["answer"].encode())<1650 or len(record["prompt"].encode())>1050:
                continue
            if start:
                start-=1
            else:
                yield record


def destination():
    # WSL's virtual capacity does not guarantee Windows backing storage.
    if min(shutil.disk_usage(p).free for p in (ROOT,"/mnt/c"))>=10*1024**3:
        return DATA
    if not Path("/mnt/d").is_mount() or shutil.disk_usage("/mnt/d").free<12*1024**3:
        raise OSError("Insufficient physical disk space for another shard")
    COLD.mkdir(exist_ok=True,parents=True)
    return COLD


def publish(partial,final,link):
    """Measure while the file is open. DrvFS may briefly hide a renamed file."""
    with partial.open("rb") as f:
        os.fsync(f.fileno())
        size=os.fstat(f.fileno()).st_size
        checksum=hashlib.file_digest(f,"sha256").hexdigest()
    if partial!=final:
        partial.replace(final)
    if final!=link and not link.is_symlink():
        link.symlink_to(final)
    for delay in (0,.25,.5,1,2,4,8,16,30):
        time.sleep(delay)
        try:
            with link.open("rb") as f:
                if os.fstat(f.fileno()).st_size!=size or f.read(8)!=b"DS4BULK1":
                    raise ValueError(f"Incorrect shard after publish: {link}")
            return size,checksum
        except FileNotFoundError:
            continue
    raise FileNotFoundError(f"Unreachable after rename: {link}")


def collect(recover_only=False):
    DATA.mkdir(exist_ok=True)
    manifest=DATA/"manifest.json"
    provenance=json.loads((SOURCES/"provenance.json").read_text())
    for name,value in provenance.items():
        if name.endswith(".jsonl") and digest(SOURCES/name)!=value:
            raise ValueError(f"{name} changed")
    hashes=[]
    for shard in (MODEL,Path(str(MODEL).replace("00001-of","00002-of"))):
        expected,details=json.loads(Path(str(shard)+".verified.json").read_text())
        st=shard.stat()
        if [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns]!=details:
            if digest(shard)!=expected:
                raise ValueError("GGUF changed")
        hashes.append(expected)
    meta=dict(format="DS4BULK1",model=MODEL.name,model_sha256=hashes,source=provenance,
              binary=digest(BINARY),profile=digest(PROFILES),chunk=CHUNK,limit=LIMIT,target=GOAL,
              mode="teacher-forced",history=128,horizon=40,steps=4)
    state=json.loads(manifest.read_text()) if manifest.exists() else dict(meta=meta,shards=[])
    if state["meta"]!=meta:
        raise ValueError("Incompatible collection")
    counts=collections.Counter()
    cursor=collections.Counter()
    for shard in state["shards"]:
        if digest(DATA/shard["file"])!=shard["sha256"]:
            raise ValueError(f"Corrupt shard {shard['file']}")
        for seq in shard["sequences"]:
            key=shard["split"],seq["domain"]
            counts[key]+=seq["used"]
            cursor[key]+=1
    target={(s,d):GOAL*x*y//10000 for s,x in SPLITS.items() for d,y in SHARES.items()}
    streams={k:source(*k,cursor[k]) for k in target}
    started=time.monotonic()
    previous_seconds=sum(sh["seconds"] for sh in state["shards"])
    while sum(counts.values())<GOAL:
        split=min(SPLITS,key=lambda s:sum(counts[s,d] for d in SHARES)/SPLITS[s])
        est=counts.copy()
        planned=collections.Counter()
        group=[]
        for _ in range(8 if not state["shards"] else 48):
            available=[d for d in SHARES if counts[split,d]+planned[d]<target[split,d]]
            if not available:
                break
            domain=min(available,key=lambda d:est[split,d]/target[split,d])
            key=split,domain
            row=next(streams[key],None)
            if row is None:
                raise ValueError(f"Source exhausted {key}")
            row["limit"]=min(LIMIT,target[key]-counts[key]-planned[domain])
            planned[domain]+=row["limit"]
            est[key]+=min(row["limit"],len(row["answer"])//3)
            group.append(row)
        if not group:
            raise ValueError("No complete shard can be scheduled")
        name=f"trace-{len(state['shards']):05d}.m5"
        link=DATA/name
        # A committed filename without a manifest entry means interruption
        # after rename. Reconstruct the identical plan from the verified cursor.
        final=link.readlink() if link.is_symlink() else link
        if final not in (link,COLD/name,COLD/"blobs"/name):
            raise ValueError(f"Unexpected shard location: {final}")
        if final==link and not link.exists() and (COLD/name).is_file():
            final=COLD/name
        start=time.monotonic()
        recovered=final.is_file()
        if recovered:
            partial=final
            print("RECOVER",name,split,len(group),final,flush=True)
        else:
            if link.is_symlink():
                raise FileNotFoundError(f"Missing linked shard {final}")
            if recover_only:
                return
            folder=destination()
            if folder==COLD:
                # A mapped file may stay inaccessible after a DrvFS rename.
                # Write once to its permanent backing path. The WSL link
                # is created only after validation, so unlinked blobs are
                # never treated as completed shards on restart.
                folder=folder/"blobs"
                folder.mkdir(exist_ok=True)
                final=partial=folder/name
            else:
                final=folder/name
                partial=folder/(name+".pending")
            print("BEGIN",name,split,len(group),folder,flush=True)
            for attempt in range(3):
                try:
                    run_binary(group,partial)
                    break
                except subprocess.CalledProcessError:
                    if attempt==2:
                        raise
                    time.sleep(20)
        sequences=[]
        for row,(tokens,_,_,_,g,_) in zip(group,records(partial,check=True),strict=True):
            if len(g)>row["limit"]:
                raise ValueError("Overrun")
            counts[split,row["domain"]]+=len(g)
            seq={k:row[k] for k in ("id","hash","answer_hash","source","domain")}
            sequences.append(dict(seq,rows=len(tokens),used=len(g)))
        size=sum(q["used"] for q in sequences)
        file_size,checksum=publish(partial,final,link)
        elapsed=time.monotonic()-start
        if recovered:
            # Exclude recovery I/O from throughput; retain the original wall time
            # when the previous progress timestamp predates the file.
            last=json.loads((ROOT/"progress.json").read_text()) if (ROOT/"progress.json").exists() else {}
            elapsed=max(0.,final.stat().st_mtime-last.get("updated",time.time()))
            previous_seconds+=elapsed
        state["shards"].append(dict(file=name,bytes=file_size,split=split,
                                    sha256=checksum,origins=size,sequences=sequences,
                                    recovered=recovered,seconds=elapsed))
        total=sum(counts.values())
        rate=total/(previous_seconds+time.monotonic()-started)
        state["origins"]=total
        write(manifest,state)
        write(ROOT/"progress.json",dict(stage="collect",origins=total,rate=rate,
                remaining_hours=(GOAL-total)/max(rate,.001)/3600,
                counts={f"{s}_{d}":counts[s,d] for s,d in target},updated=time.time()))
        print(f"SEALED {name} total={total:,} rate={rate:.2f} origins/s",flush=True)
    if counts!=target:
        raise ValueError("Source quotas not met")
    print("COLLECTION COMPLETE",counts,flush=True)


if __name__=="__main__":
    collect()
