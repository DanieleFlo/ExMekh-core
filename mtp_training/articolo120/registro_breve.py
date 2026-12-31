"""Incremental archive sidecar. No access to CUDA or to training control files in write mode."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import datetime
import fcntl
import hashlib
import json
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "strumenti"))
from pesi import pair
from provenienza import BASE, OUT, ROOT, RUN, check, load, sha, sums, verify
from tabelle import export, table

LIVE = OUT / "registro"
RAW = LIVE / "risultati120"
ZIPS = OUT / "fotografie"


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def write(p, b):
    if not isinstance(b, bytes):
        b = b.encode()
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + ".tmp")
    t.write_bytes(b)
    t.replace(p)


def data(p, obj):
    write(p, json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))


def sig(p):
    stat = p.stat()
    return [stat.st_mtime_ns, stat.st_size, stat.st_ino]


def scan():
    paths = {
        p: Path("risultati120") / p.relative_to(RUN)
        for p in RUN.rglob("*")
        if p.suffix in (".json", ".csv", ".md", ".png") and p.is_file()
    }
    for p in [
        ROOT / "pipeline.log",
        ROOT / "progress.json",
        *ROOT.glob("pause*.json"),
        *ROOT.glob("error*.json"),
        ROOT / "done.json",
    ]:
        if p.exists():
            paths[p] = Path("log") / p.name
    return paths


def mirror():
    index = OUT / "indice.json"
    old = load(index) if index.exists() else {}
    new = {}
    sources = scan()
    for p, n in sources.items():
        dest = LIVE / n
        key = n.as_posix()
        s = sig(p)
        if old.get(key, {}).get("stat") == s and dest.is_file():
            new[key] = old[key]
            continue
        b = p.read_bytes()
        if p.suffix == ".json":
            json.loads(b)
        if p.suffix == ".png":
            check(b.endswith(b"IEND\xaeB`\x82"), n)
        check(sig(p) == s, "changing file " + key)
        if dest.exists() and p.name == "metrics.json":
            before = load(dest)
            after = json.loads(b)
            check(
                after["config"] == before["config"]
                and after["history"][: len(before["history"])] == before["history"],
                key,
            )
        write(dest, b)
        new[key] = {"stat": s, "sha256": hashlib.sha256(b).hexdigest()}
    for p, n in sources.items():
        if p.name == "metrics.json":
            check(sig(p) == new[n.as_posix()]["stat"], p)
    data(index, new)
    return new


def archive_weights(force):
    for p in sorted(RAW.rglob("metrics.json")):
        r = load(p)
        key = p.parent.relative_to(RAW)
        finished = (
            key.parts[0] == "screen"
            or len(r["history"]) == r["config"]["epochs"]
            or (p.parent / "trial.json").exists()
        )
        if force or finished:
            pair(RUN / key, load(p.parent / "run.json"), r)
    entries = [load(p) for p in sorted((OUT / "pesi").rglob("*.json"))]
    table(LIVE / "checkpoint.csv", entries)
    return entries


def frozen(label, entries):
    dst = ZIPS / (label + ".zip")
    if dst.exists():
        check(sha(dst) == dst.with_suffix(".sha256").read_text().split()[0], dst)
        return
    ZIPS.mkdir(exist_ok=True, parents=True)
    tmp = dst.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as z:
        for p in sorted(LIVE.rglob("*")):
            if p.is_file() and p.suffix != ".tmp":
                z.write(p, p.relative_to(LIVE))
        z.write(BASE / "SHA256SUMS", "base.sha256")
        z.write(OUT / "continuita.json", "continuita.json")
        for code in sorted((OUT / "breve").glob("*")):
            if code.is_file():
                z.write(code, "breve/" + code.name)
        for p in (OUT / "strumenti").glob("*.py"):
            z.write(p, "strumenti/" + p.name)
        for p in OUT.glob("*.md"):
            z.write(p, p.name)
        z.writestr("pesi.sha256", "".join(f"{e['sha256']}  {e['file']}\n" for e in entries))
    with zipfile.ZipFile(tmp) as z:
        check(z.testzip() is None, label)
        for row in z.read("SHA256SUMS").decode().splitlines():
            h, n = row.split("  ", 1)
            check(hashlib.sha256(z.read(n)).hexdigest() == h, n)
    write(dst.with_suffix(".sha256"), sha(tmp) + "  " + dst.name + "\n")
    tmp.replace(dst)


def collect_controls():
    import csv

    rows = []
    with (LIVE / "prove.csv").open(encoding="utf-8-sig") as f:
        for x in csv.DictReader(f):
            name = x["run"].split("/")[-1]
            if x["stage"] not in ("search", "search_b"):
                continue
            if name.startswith("trial-") and name != "trial-00":
                continue
            if x["state"] == "partial" and (RAW / "comparison/budget.json").exists():
                x["state"] = "incomplete_at_cutoff"
            x["variant"] = "A-base" if name == "trial-00" else name.rsplit("-", 1)[0]
            rows.append(x)
    table(LIVE / "controlli_brevi.csv", rows)


def snapshot(force=False):
    check(shutil.disk_usage(OUT).free > 24 * 1024**3, "space")
    index = mirror()
    ex = load(RAW / "experiment.json")
    for n in ("audit", "design"):
        check(sha(RAW / (n + ".json")) == ex[n], n)
    check(
        sha(RAW / "experiment.json")
        == load(BASE / "codice/mtp_training/routing120/search_b.lock.json")["parent_sha256"],
        "parent",
    )
    check(sha(BASE / "dati/manifest.json") == ex["manifest"], "manifest")
    for p in RAW.glob("final/*/test.json"):
        check((RAW / "final/decision.json").exists(), p)
    status = load(LIVE / "log/progress.json")
    info = export(RAW, LIVE)
    collect_controls()
    complete = (RAW / "final/finished.json").exists()
    if complete:
        subprocess.run(
            [sys.executable, str(BASE / "codice/mtp_training/routing120/evidence.py"), str(RAW)],
            check=True,
        )
    labels = []
    for n, path in [
        ("01_fase_1_e_avvio_A", "screen/round-60.json"),
        ("02_ricerca_A", "search/selected.json"),
        ("03_confronto_AB", "comparison/selected.json"),
        ("04_validazione", "final/decision.json"),
        ("05_finale", "final/finished.json"),
    ]:
        if (RAW / path).exists() and not (ZIPS / (n + ".zip")).exists():
            labels.append(n)
    entries = archive_weights(force or bool(labels) or status["stage"] == "paused")
    info.update(
        utc=now(),
        progress=status,
        checkpoints=len(entries),
        png=sum(k.endswith(".png") for k in index),
        final_verified=complete,
        base_sha256=sha(BASE / "SHA256SUMS"),
    )
    data(LIVE / "stato.json", info)
    header = [
        "# Risultati registrati",
        "",
        "[Piano breve attivo](../PIANO_BREVE.md) · [Confronti del piano breve](controlli_brevi.csv)",
        "",
        f"Aggiornamento UTC {info['utc']}. Le epoche sono quelle interamente concluse.",
        "",
        f"{info['runs']} esecuzioni · {info['epochs']} epoche · {info['seconds'] / 3600:.2f} ore cumulate per epoca · {len(entries)} checkpoint archiviati · {info['png']} grafici.",
        "",
        "## Fase 1 · validazione delle sei configurazioni arrivate a 60 epoche",
        "",
        "| Architettura e taglia | Epoca scelta | Composito | Classico | Differenza (p.p.) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in info["leaders"]:
        header.append(
            f"| {r['run'].split('/')[-1]} | {r['epoch']} | {r['net_score']:.3%} | {r['classic_score']:.3%} | {r['delta_pp']:+.3f} |"
        )
    header += [
        "",
        "Pannello di validazione della fase 1. Composito medio di Recall@8, 16 e 32 su sei fasce. Le fasi usano campioni differenti.",
        "",
    ]
    if (RAW / "comparison/selected.json").exists():
        budget = load(RAW / "comparison/budget.json")
        seeds = ", ".join(str(seed) for seed in budget["matched_seeds"]) or "ripiego per scadenza"
        header += ["## Tre finalisti · seed comuni o criterio di ripiego", seeds, ""]
        for w in load(RAW / "comparison/selected.json"):
            c = w["config"]
            header.append(
                f"- {c['arch']} {c['size']} · ricerca {w['source']} · LR {c['lr']:g} · batch {c['batch']} · media {w['mean']:.3%} · classico {w['classic']:.3%}"
            )
    header += [
        "",
        "[Risultati finali verificati](risultati120/evidence/results.md)"
        if complete
        else "Studio in corso. Le prestazioni finali sul test saranno riportate solo dopo la verifica delle tabelle.",
    ]
    write(LIVE / "SINTESI.md", "\n".join(header) + "\n")
    checks = "".join(v["sha256"] + "  " + k + "\n" for k, v in sorted(index.items()))
    checks += sums(
        LIVE,
        [
            p
            for p in LIVE.iterdir()
            if p.is_file() and p.name != "SHA256SUMS" and p.suffix != ".tmp"
        ],
    )
    write(LIVE / "SHA256SUMS", checks)
    if labels or force:
        verify(LIVE)
    for label in labels:
        frozen(label, entries)
    print(info["utc"], info["epochs"], info["runs"], len(entries), labels, flush=True)
    return complete and (LIVE / "log/done.json").exists()


def trigger():
    return (
        sorted(
            (str(p), sig(p)) for p in RUN.rglob("*") if p.suffix in (".json", ".png", ".csv", ".md")
        )
        + [(str(p), sig(p)) for p in (ROOT / "done.json", ROOT / "error.json") if p.exists()]
        + [load(ROOT / "progress.json")["stage"]]
    )


def main():
    with (OUT / "registro.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if sys.argv[1:] == ["--once"]:
            snapshot(True)
            return
        if sys.argv[1:] == ["--verify"]:
            verify(BASE)
            verify(LIVE)
            for p in (OUT / "pesi").rglob("*.json"):
                e = load(p)
                check(sha(OUT / e["file"]) == e["sha256"], p)
            for p in ZIPS.glob("*.zip"):
                check(sha(p) == p.with_suffix(".sha256").read_text().split()[0], p)
            print("verified archive")
            return
        check(sys.argv[1:] == ["--watch"], "--once | --watch | --verify")
        prev = None
        while not (OUT / "STOP").exists():
            try:
                current = trigger()
                if current != prev:
                    if snapshot():
                        return
                    prev = current
            except Exception:  # noqa: BLE001 - record failure and retry without stopping training
                print(now(), flush=True)
                traceback.print_exc()
            time.sleep(60)


if __name__ == "__main__":
    main()
