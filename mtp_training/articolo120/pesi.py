"""Preserve original PyTorch files at study milestones. Never resume from an archive."""

import hashlib
import json
import shutil

from provenienza import OUT, RUN, check, load, sha


def capture(path, meta, r, tag, epoch):
    key = path.relative_to(RUN)
    src = path / (tag + ".pt")
    dst = OUT / "pesi" / key / f"{tag}-{epoch:03d}.pt"
    record = dst.with_suffix(".json")
    if record.exists():
        info = load(record)
        check(
            dst.stat().st_size == info["bytes"]
            and info["epoch"] == epoch
            and info["run"] == key.as_posix(),
            key,
        )
        return info
    import torch

    dst.parent.mkdir(parents=True, exist_ok=True)
    check(shutil.disk_usage(OUT).free > 24 * 1024**3, "space")
    tmp = dst.with_suffix(".part")
    h = hashlib.sha256()
    try:
        with src.open("rb") as f, tmp.open("wb") as w:
            for chunk in iter(lambda: f.read(4 << 20), b""):
                h.update(chunk)
                w.write(chunk)
        check(sha(tmp) == h.hexdigest(), key)
        ck = torch.load(tmp, map_location="meta", weights_only=True)
        check(ck["epoch"] == epoch, key)
        if tag == "last":
            check(
                ck["meta"] == meta
                and ck["history"] == r["history"]
                and ck["best_epoch"] == r["best_epoch"],
                key,
            )
        else:
            check(
                ck["config"] == meta["config"] and ck["identity"] == meta["identity"],
                key,
            )
        check(load(path / "metrics.json") == r, key)
        info = {
            "run": key.as_posix(),
            "kind": tag,
            "epoch": epoch,
            "bytes": tmp.stat().st_size,
            "sha256": h.hexdigest(),
            "file": dst.relative_to(OUT).as_posix(),
        }
        if dst.exists():
            check(sha(dst) == h.hexdigest(), key)
        else:
            tmp.replace(dst)
        rt = record.with_suffix(".json.tmp")
        rt.write_text(json.dumps(info))
        rt.replace(record)
        print("checked", key, tag, epoch, flush=True)
        return info
    finally:
        tmp.unlink(missing_ok=True)


def pair(folder, meta, r):
    return [
        capture(folder, meta, r, t, e)
        for t, e in (("best", r["best_epoch"]), ("last", len(r["history"])))
    ]


if __name__ == "__main__":
    for p in sorted((RUN / "screen").glob("*/metrics.json")):
        pair(p.parent, load(p.parent / "run.json"), load(p))
