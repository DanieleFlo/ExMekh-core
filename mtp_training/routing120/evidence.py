"""Generate and independently verify the final tables from a copy of the results.

No torch, Qwen weights, input texts, checkpoint deserialization or GPU required.
"""

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def composite(method):
    # Reconstruct independently from the per-horizon series, not the saved bands.
    scores = []
    for k in ("8", "16", "32"):
        series = method[k]["h"]
        if len(series) != 120 or not all(v is not None and 0 <= v <= 1 for v in series):
            raise ValueError("Incomplete horizon coverage")
        bounds = (0, 4, 19, 30, 40, 80, 120)
        scores.extend(sum(series[a:b]) / (b - a) for a, b in itertools.pairwise(bounds))
    result = sum(scores) / 18
    if not math.isclose(result, method["score"], rel_tol=0, abs_tol=1e-12):
        raise ValueError("Inconsistent Recall composite")
    return result


def tables(root):
    final = root / "final"
    ranked = load(final / "ranking.json")
    order = [(-row["score"], row["parameters"], row["folder"]) for row in ranked]
    if order != sorted(order) or len({r["config"]["arch"] for r in ranked}) != len(ranked):
        raise ValueError("Invalid validation order")
    csv_text = io.StringIO()
    writer = csv.writer(csv_text, lineterminator="\n")
    writer.writerow(
        [
            "split",
            "validation_rank",
            "arch",
            "size",
            "seed",
            "best_epoch",
            "epochs",
            "parameters",
            "batch",
            "lr",
            "schedule",
            "dropout",
            "block",
            "weighted",
            "method",
            "composite",
            "K",
            "recall_1_120",
            "recall_20_30",
            "recall_81_120",
            "origins_1",
            "origins_120",
        ]
    )
    text = [
        "# Predizione degli esperti di Qwen4 Q8_0",
        "",
        (
            "Ordine fissato sulla validazione. Il confronto primario sul test è prima rete contro doppio decadimento. "
            "Le altre righe sono descrittive. Il composito pesa allo stesso modo sei fasce e K 8, 16, 32. "
            "Le colonne R@K sono medie sui 120 orizzonti."
        ),
        "",
    ]
    for split, name in (("val", "decision.json"), ("test", "test-report.json")):
        decision = load(final / name)
        if (
            decision["split"] != split
            or decision["ranking_sha256"] != sha(final / "ranking.json")
            or decision["winner"] != ranked[0]["folder"]
            or decision["sha256"] != ranked[0]["sha256"]
        ):
            raise ValueError("Decision does not match the validation ranking")
        text.extend(
            [
                "## " + ("Validazione" if split == "val" else "Test"),
                "",
                "| Pos. val | Rete | Metodo | Composito | R@32 | R@64 | R@90 |",
                "|---:|---|---|---:|---:|---:|---:|",
            ]
        )
        for index, row in enumerate(ranked, 1):
            c = row["config"]
            folder = final / Path(row["folder"]).name
            path = folder / (split + ".json")
            expected = row["val_sha256"] if split == "val" else decision["test_sha256"][folder.name]
            if sha(path) != expected:
                raise ValueError(f"Changed evaluation {folder.name}/{split}")
            result = load(path)
            if result["checkpoint_sha256"] != row["sha256"] or result["split"] != split:
                raise ValueError("Mismatched checkpoint or split")
            if split == "val" and result["net"]["score"] != row["score"]:
                raise ValueError("Inconsistent validation score")
            if index == 1 and not math.isclose(
                result["net"]["score"] - result["classic"]["score"],
                decision["vs_classic"]["delta"],
                abs_tol=1e-10,
            ):
                raise ValueError("Inconsistent primary effect")
            for key, method in (
                ("net", "Rete"),
                ("classic", "Doppio decadimento"),
                ("lfu128", "LFU128"),
            ):
                values = result[key]
                score = composite(values)
                obs = values["observations"]
                for k in sorted([int(s) for s in values if s.isdigit()]):
                    metric = values[str(k)]
                    writer.writerow(
                        [
                            split,
                            index,
                            c["arch"],
                            c["size"],
                            c["seed"],
                            row["best_epoch"],
                            row["done"],
                            row["parameters"],
                            c["batch"],
                            c["lr"],
                            c["schedule"],
                            c["dropout"],
                            c["block"],
                            c["weighted"],
                            key,
                            score,
                            k,
                            metric["avg"],
                            metric["bands"][2],
                            metric["bands"][5],
                            obs[0] // 320,
                            obs[119] // 320,
                        ]
                    )
                rr = " | ".join(f"{values[k]['avg']:.3%}" for k in ("32", "64", "90"))
                text.append(
                    f"| {index} | {c['arch']} {c['size']} | {method} | {score:.3%} | {rr} |"
                )
        effect = decision["vs_classic"]
        low = effect["interval95"]
        interval = f"{low[0] * 100:+.3f} … {low[1] * 100:+.3f} p.p." if low else "non stimabile"
        text.extend(
            [
                "",
                (
                    f"Differenza tra prima rete e classico {effect['delta'] * 100:+.3f} p.p. "
                    f"su {effect['responses']} risposte. IC 95% da bootstrap appaiato per risposta {interval}."
                ),
                "",
            ]
        )
        clean = effect["delta_without_near_duplicates"]
        if clean is not None:
            text.extend(
                [
                    f"Escludendo {effect['excluded']} risposte simili, differenza {clean * 100:+.3f} p.p.",
                    "",
                ]
            )
    text.extend(
        [
            (
                "Gli intervalli riguardano i checkpoint fissati. La variabilità del training finale tra seed rimane da misurare. "
                "Le tracce derivano da risposte pubbliche, con genitore MTP già disponibile. Il throughput in generazione libera richiede una misura dedicata."
            ),
            "",
        ]
    )
    return {"results.csv": csv_text.getvalue(), "results.md": "\n".join(text)}


def export(root):
    evidence = root / "evidence"
    outputs = tables(root)
    evidence.mkdir(parents=True, exist_ok=True)
    for name, value in outputs.items():
        dest = evidence / name
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(value.encode())
        tmp.replace(dest)


def verify(root):
    for name, value in tables(root).items():
        if (root / "evidence" / name).read_bytes() != value.encode():
            raise ValueError(f"Table mismatch: {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    verify(parser.parse_args().root)
    print("OK: ranking, paired primary effect, evaluation hashes and tables")
