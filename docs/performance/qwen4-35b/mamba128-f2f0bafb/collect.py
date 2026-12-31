"""Reconcile selected, uploaded, reused and displaced triplets, independently of timing."""

import csv
import hashlib
import json
import re
import sys
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_run(d, tag, transactions):
    log = (d / f"{tag}.log").read_text()
    with (d / f"{tag}.csv").open() as f:
        (row,) = csv.DictReader(f)

    def number(key):
        matches = re.findall(r"\b" + key + r"=(\d+\.?\d*)", log)
        return float(matches[-1]) if matches else 0

    assert int(row["ctx_tokens"]) == 130944 and int(row["gen_tokens"]) == 96
    assert "Mamba prefill start=" not in log
    active = not tag.startswith("stable")
    expected = {
        "cost": "cost",
        "hmm": "hmm",
        "classic": "classic",
        "classic16": "classic",
        "mamba": "mamba-cpu",
        "future": "mamba-cpu",
        "consensus": "consensus",
    }
    policies = set(re.findall(r"Mamba decode .*?policy=(\S+)", log))
    assert policies == ({expected[tag.split("-")[0]]} if active else set()), tag
    assert (
        not number("mismatches")
        and not number("fallback")
        and not number("anticipated")
    )
    traffic = re.search(
        r"reuse traffic prefill=(\d+)/\d+ decode=(\d+)/(\d+) mtp=(\d+)/(\d+)", log
    )
    pre, h, reload, mh, mr = map(int, traffic.groups())
    assert h + mh == number("expert_H2D")
    pending, resident = {}, {}
    exchange = []
    step = 0
    trace = []
    for line in log.splitlines():
        if line.startswith("ds4-bench: decode logits "):
            step = int(re.search(r"completed=(\d+)", line)[1])
            trace.append(line)
        if line.startswith("ds4: Qwen admit "):
            event = dict(re.findall(r"(\w+)=([\d.]+)", line))
            pending[event["layer"], event["admit"], event["victim"]] = dict(
                tag=tag, before_admit=step, **event
            )
        if line.startswith("ds4: Qwen exchange "):
            info = dict(re.findall(r"(\w+)=(\d+)", line))
            layer, e, v = (info[k] for k in ("layer", "admit", "victim"))
            swap = pending.pop((layer, e, v))
            swap.update(
                before_copy=step,
                h2d=int(info["h2d"]),
                d2h=int(info["d2h"]),
                before_first_hit="",
                before_eviction="",
            )
            old = resident.pop((layer, v), None)
            if old:
                old["before_eviction"] = step
            assert (layer, e) not in resident
            resident[layer, e] = swap
            exchange.append(swap)
        if line.startswith("ds4: Qwen first use "):
            layer, e = re.search(r"layer=(\d+) expert=(\d+)", line).groups()
            resident[layer, e]["before_first_hit"] = step
    published = re.search(r"background promotions=(\d+)", log)
    copied = int(published[1]) if published else 0
    if "-time" not in tag:
        assert step == 96
        assert len(exchange) == copied
        assert sum(x["h2d"] for x in exchange) == h + mh
        assert sum(x["before_first_hit"] != "" for x in exchange) == number(
            "first_hits"
        )
        transactions.extend(exchange)
    if tag.startswith(("cost", "hmm")):
        assert all(
            float(x["benefit"]) >= 1
            and float(x["benefit"]) > float(x["cost"]) * 1.1 + 0.049998
            for x in exchange
        )
        assert number("measured copies") <= copied
        if "-cap" in tag:
            if "-time" not in tag:
                assert number("measured copies") == log.count("Qwen copy sample bytes=")
            assert bool(number("link_GBs")) == (number("measured copies") >= 3)
        else:
            assert not copied or number("link_GBs") > 0
    elif tag.startswith("consensus-uni"):
        assert all(
            float(x["benefit"]) > 1 - (255 / 256) ** 64 - 1e-6
            and float(x["benefit"]) > float(x["cost"]) * 1.1 + 0.049998
            for x in exchange
        )
    elif tag.startswith("consensus"):
        assert all(float(x["benefit"]) - float(x["cost"]) >= 0.499999 for x in exchange)
    blobs = [
        sha((d / tag / f"frontier_130944.{ext}.json").read_bytes())
        for ext in ("logits", "decode")
    ]
    accept = re.search(r"(\d+) verify cycles, (\d+) drafts accepted", log)
    assert bool(accept) == ("-mtp" in tag)
    tokens = json.loads((d / tag / "frontier_130944.decode.json").read_text())[
        "generated_tokens"
    ]
    assert len(tokens) == 96
    capacity = re.search(r"complete_expert_capacity=(\d+)", log)
    return dict(
        tag=tag,
        **row,
        link_GBs=number("link_GBs"),
        samples=int(number("measured copies")),
        sample_ms="|".join(re.findall(r"copy sample bytes=\d+ ms=([\d.]+)", log)),
        predict_ms=sum(map(float, re.findall(r"predict_ms=([\d.]+)", log))),
        capacity=capacity[1],
        slots=int(number("slots")),
        tokens_sha=sha(json.dumps(tokens).encode()),
        prefill_h2d=pre,
        expert_h2d=h + mh,
        reload_bytes=reload + mr,
        expert_d2h=sum(x["d2h"] for x in exchange) if trace else "",
        kv_h2d=int(number("KV_H2D")),
        disk=int(number("SSD_bytes")),
        cpu_h2d=int(number("CPU_H2D_bytes")),
        cpu_d2h=int(number("activation_D2H_bytes")),
        cpu_pairs=int(number("CPU_pairs")),
        wait_ms=number("CPU_wait_ms"),
        evaluated=int(number("evaluated")),
        selected=int(number("promotions")),
        filtered=int(number("filtered")),
        copied=copied,
        first_hits=int(number("first_hits")),
        evicted_unread=sum(
            x["before_eviction"] != "" and x["before_first_hit"] == "" for x in exchange
        )
        if trace
        else "",
        route_taps=int(number("reused")),
        forecasts=len(re.findall(r"Mamba decode .*predict_ms=", log)),
        cycles=accept[1] if accept else "",
        accepted=accept[2] if accept else "",
        prompt_sha=blobs[0],
        decode_sha=blobs[1],
        trace_sha=sha("\n".join(trace).encode()) if trace else "",
    )


def main():
    d, out = map(Path, sys.argv[1:3])
    raw, transactions = [], []
    references = {}
    for tag in sys.argv[3:]:
        r = read_run(d, tag, transactions)
        kind = "mtp" if "-mtp" in tag else "greedy" if "-greedy" in tag else "teacher"
        keys = ["prompt_sha", "decode_sha", "cycles", "accepted"]
        if r["trace_sha"]:
            keys.append("trace_sha")
        for key in keys:
            assert references.setdefault((kind, key), r[key]) == r[key], (tag, key)
        assert (
            references.setdefault(("all", "prompt_sha"), r["prompt_sha"])
            == r["prompt_sha"]
        )
        if kind != "teacher":
            assert (
                references.setdefault(("greedy", "tokens_sha"), r["tokens_sha"])
                == r["tokens_sha"]
            ), tag
        if "-cap" in tag:
            for key in ["slots", "capacity", "prefill_h2d"]:
                assert references.setdefault(("cap", key), r[key]) == r[key], (tag, key)
        raw.append(r)
        print(
            tag,
            r["gen_tps"],
            r["cpu_pairs"],
            r["selected"],
            r["copied"],
            r["first_hits"],
            r["expert_h2d"],
            r["expert_d2h"],
            r["evicted_unread"],
        )
    for name, rows in [("runs", raw), ("exchanges", transactions)]:
        if rows:
            with (out / f"{name}.csv").open("w") as f:
                w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                w.writeheader()
                w.writerows(rows)


if __name__ == "__main__":
    main()
