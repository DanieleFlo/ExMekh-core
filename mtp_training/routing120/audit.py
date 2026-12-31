"""Audit only source text fingerprints and sequence metadata, never test routes."""

import json
import re
import unicodedata
from collections import Counter, defaultdict
from hashlib import blake2b, file_digest, sha256

from .data import SPLITS, partition


def shingles(text):
    words = re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())
    if len(words) < 5:
        return set()
    return {
        int.from_bytes(blake2b(" ".join(words[j : j + 5]).encode(), digest_size=8).digest())
        for j in range(len(words) - 4)
    }


def overlaps(rows, field):
    """Jaccard >= .8 on unique word 5-grams. Exact prefix filter under one shared order."""
    sets = [shingles(r[field]) for r in rows]
    frequencies = Counter(x for s in sets for x in s)
    inverted = defaultdict(list)
    counts = Counter()
    flagged = defaultdict(set)
    for i, current in enumerate(sets):
        if not current:
            continue
        candidates = set()
        for key in sorted(current, key=lambda x: (frequencies[x], x))[: len(current) // 5 + 1]:
            candidates.update(inverted[key])
            inverted[key].append(i)
        for j in candidates:
            a, b = rows[j]["split"], rows[i]["split"]
            if a == b or 5 * min(len(current), len(sets[j])) < 4 * max(len(current), len(sets[j])):
                continue
            if 9 * len(current & sets[j]) >= 4 * (len(current) + len(sets[j])):
                counts[a + "->" + b] += 1
                flagged[b].add(i)
    return {
        "pairs": dict(counts),
        "flagged": {s: len(ids) for s, ids in flagged.items()},
        "unscored": sum(not s for s in sets),
        "groups": {s: sorted(rows[i]["group"] for i in ids) for s, ids in flagged.items()},
    }


def audit(manifest, sources, seed):
    parts = partition(manifest, None, seed)
    meta = {}
    report = {}
    for split in SPLITS:
        selected = [
            manifest["shards"][i]["sequences"][j]
            for i, js in sorted(parts[split].items())
            for j in sorted(js)
        ]
        for group, r in enumerate(selected):
            if r["hash"] in meta:
                raise ValueError("Repeated prompt")
            meta[r["hash"]] = (split, r, group)
        report[split] = {
            "sequences": len(selected),
            "origins": sum(r["used"] for r in selected),
            "at120": sum(max(0, r["used"] - 80) for r in selected),
            "domains": dict(Counter(r["domain"] for r in selected)),
            "sources": dict(Counter(r["source"] for r in selected)),
        }
    rows = []
    provenance = json.loads((sources / "provenance.json").read_text())
    if manifest["meta"]["source"] != provenance:
        raise ValueError("Source provenance differs from collection")
    for split in SPLITS:
        for path in sorted(sources.glob(split + "-*.jsonl")):
            with path.open("rb") as f:
                if file_digest(f, "sha256").hexdigest() != provenance[path.name]:
                    raise ValueError(f"Changed source {path.name}")
                f.seek(0)
                for line in f:
                    r = json.loads(line)
                    if r["hash"] in meta:
                        orig, record, group = meta.pop(r["hash"])
                        if (
                            split != orig
                            or r["split"] != split
                            or any(
                                r[k] != record[k] for k in ("id", "answer_hash", "domain", "source")
                            )
                        ):
                            raise ValueError("Source mismatch")
                        for field, key in (("prompt", "hash"), ("answer", "answer_hash")):
                            text = " ".join(r[field].strip().casefold().split())
                            if sha256(text.encode()).hexdigest() != record[key]:
                                raise ValueError("Mismatched normalized content")
                        bucket = (
                            int(sha256(("35:" + record["hash"]).encode()).hexdigest()[:8], 16) % 100
                        )
                        if split != ("train" if bucket < 80 else "val" if bucket < 90 else "test"):
                            raise ValueError("Incorrect deterministic split")
                        rows.append(dict(r, group=group))
    if meta:
        raise ValueError("Missing original sources")
    return {
        "splits": report,
        "near": {field: overlaps(rows, field) for field in ("prompt", "answer")},
    }
