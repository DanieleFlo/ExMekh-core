"""Rebuild paired charts from JSON without reading a model or the corpus."""

import csv

from matplotlib.ticker import MaxNLocator, ScalarFormatter
from routing120.metrics import BANDS, PANEL_KS
from routing120.plots import BASE, COLORS, canvas, finish
from routing120.train import read


def table(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def fields(values):
    out = {}
    for name in ("net", "classic"):
        v = values[name]
        out[name + "_loss"] = v["loss"]
        out[name + "_score"] = v["score"]
    for k in PANEL_KS:
        for index, (lo, hi) in enumerate([(1, 120), *BANDS]):
            key = f"r{k}_{lo}_{hi}"
            for name in ("net", "classic"):
                v = values[name][str(k)]
                out[name + "_" + key] = v["bands"][index - 1] if index else v["avg"]
            out["delta_pp_" + key] = 100 * (out["net_" + key] - out["classic_" + key])
    return out


def chart(path, title, note, series, xkey, xlabel, panels):
    fig, axes = canvas(title, note, [r for r, _ in series], len(panels))
    for ax, (key, metric) in zip(axes, panels, strict=True):
        ax.set_title(metric, fontsize=11)
        ax.set_xlabel(xlabel)
        ax.xaxis.set_major_locator(MaxNLocator(7, integer=True))
        if key == "loss":
            ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        for i, (_, records) in enumerate(series):
            x = [r[xkey] for r in records]
            if i == 0:
                ax.plot(
                    x,
                    [r["classic_" + key] for r in records],
                    "--",
                    color=BASE,
                    lw=2,
                    marker="." if len(x) < 21 else None,
                )
            ax.plot(
                x,
                [r["net_" + key] for r in records],
                color=COLORS[i],
                lw=2,
                marker="." if len(x) < 21 else None,
            )
    finish(fig, path)


def progress(folder, row, records):
    table(folder / "epoche.csv", records)
    chart(
        folder / "epoche.png",
        "Cold start · validazione per epoca",
        "Pannello fisso · un prefisso da 5 a 20 turni per risposta · orizzonti +1…120 · loss in nat",
        [(row, records)],
        "epoch",
        "Epoca",
        [("loss", "Loss di validazione")] + [(f"r{k}_1_120", f"Recall@{k}") for k in (32, 64, 90)],
    )


def compare(root, split):
    items = [read(p) for p in sorted(root.glob(f"*/best-{split}.json"))]
    for mode in ("natural", "matched"):
        series = []
        long = []
        for item in items:
            row = item["row"]
            records = []
            for l, values in item[mode].items():
                rec = dict(
                    model=row["config"]["arch"],
                    epoch=row["best_epoch"],
                    split=split,
                    mode=mode,
                    turns=int(l),
                    **fields(values),
                )
                records.append(rec)
                for i, n in enumerate(values["net"]["observations"][:120]):
                    entry = {
                        "model": rec["model"],
                        "split": split,
                        "mode": mode,
                        "turns": int(l),
                        "h": i + 1,
                        "responses": n // 320,
                    }
                    for k in PANEL_KS:
                        a, b = (values[m][str(k)]["h"][i] for m in ("net", "classic"))
                        entry.update(
                            {f"net_r{k}": a, f"classic_r{k}": b, f"delta_pp_r{k}": 100 * (a - b)}
                        )
                    long.append(entry)
            series.append((row, records))
        prefix = f"{split}-{mode}"
        table(root / (prefix + ".csv"), [rec for _, records in series for rec in records])
        table(root / (prefix + "-orizzonti.csv"), long)
        title = "Primi turni" if mode == "natural" else "Stessi obiettivi al turno 20"
        for a, b in [(1, 120), (20, 30), (81, 120)]:
            chart(
                root / f"{prefix}-{a}-{b}.png",
                f"Cold start · {split} · {title}",
                f"Media per orizzonte da +{a} a +{b} · storico esplicito di esperti e MTP limitato agli stessi turni · miglior checkpoint di validazione",
                series,
                "turns",
                "Turni visibili, incluso quello corrente",
                [(f"r{k}_{a}_{b}", f"Recall@{k}") for k in (32, 64, 90)],
            )
