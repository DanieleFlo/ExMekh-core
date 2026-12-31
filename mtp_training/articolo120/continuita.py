"""Cross-check every pre-pause observation against the running study."""

import json

from provenienza import OUT, RUN, check, load, save, sha

prior = OUT.parent / "2026-12-14_2303_screen_ssd-M_ep35"
records = {}
for p in sorted((prior / "risultati120/screen").glob("*/metrics.json")):
    key = p.relative_to(prior / "risultati120")
    old = load(p)
    new = load(RUN / key)
    length = len(old["history"])
    check(old["config"] == new["config"] and old["history"] == new["history"][:length], key)
    check(load(p.parent / "run.json") == load((RUN / key).parent / "run.json"), key)
    records[str(key)] = {"epochs": length, "sha256": sha(p)}
check(sum(row["epochs"] for row in records.values()) == 625 and len(records) == 30, "pause")
for n in ("experiment", "audit", "design"):
    check(sha(prior / f"risultati120/{n}.json") == sha(RUN / f"{n}.json"), n)
summary = {
    "previous": str(prior),
    "sha256_index": sha(prior / "SHA256SUMS"),
    "matches": 625,
    "runs": records,
}
save(OUT / "continuita.json", json.dumps(summary, indent=2))
print("625 epochs, 30 configurations, same design, audit and experiment")
