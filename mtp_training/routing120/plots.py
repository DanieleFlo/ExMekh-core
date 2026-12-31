"""Every figure includes the matched classical reference. No synthetic scores."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from .metrics import ABLATIONS, BANDS, LARGE_KS, PANEL_KS
from .models import AR, NAMES
from .reference import LEGEND
from .train import read

INK = "#162e44"
COLORS = ["#00786e", "#3955b0", "#944991", "#95711b"]
BASE = "#ca4917"
MUTE = "#576776"
BAND_LABELS = [f"{i}–{j}" for i, j in BANDS]


def label(row):
    c = row["config"]
    style = f"AR ×{c['block']}" if c["arch"] in AR else "diretto"
    return (
        f"{NAMES[c['arch']]} {c['size']} · {row['parameters'] / 1e6:.2f}M · {style}  |  "
        f"Q8 {row['origins']:,} · best {row['best_epoch']}/{row['done']} ep. · "
        f"B{c['batch']} · LR {c['lr']:g} {c['schedule']} · drop {c['dropout']:g} · "
        f"seed {c['seed']}"
        + (" · pesi router" if c.get("weighted") else "")
        + (
            f" · {Path(row['folder']).name} · WD {c['wd']:g} · clip {c['clip']:g}"
            if c.get("phase") == "search"
            else ""
        )
    )


def canvas(title, note, rows, panels, legacy=False):
    fig, axes = plt.subplots(1, panels, figsize=(15, 5.25 + 0.32 * len(rows)))
    height = fig.get_figheight()
    fig.subplots_adjust(
        left=0.065,
        right=0.981,
        top=1 - 1.10 / height,
        bottom=(1.03 + 0.29 * len(rows) + 0.28 * legacy) / height,
        wspace=0.25,
    )
    fig.text(0.033, 1 - 0.38 / height, title, color=INK, fontsize=17, weight="bold")
    fig.text(0.034, 1 - 0.69 / height, note, color=MUTE, fontsize=10)
    handles = [Line2D([], [], color=BASE, lw=2.3, ls="--", label=LEGEND)]
    if legacy:
        handles.append(
            Line2D(
                [],
                [],
                color=MUTE,
                lw=2,
                ls=":",
                label="Riferimento storico LFU128 · frequenza fissa su 128 posizioni e recenza",
            )
        )
    handles += [
        Line2D([], [], color=color, lw=2.5, label=label(r))
        for color, r in zip(COLORS, rows, strict=False)
    ]
    fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.027, 0.017),
        handlelength=3.0,
        frameon=False,
        fontsize=9.6,
        labelcolor=INK,
    )
    for ax in np.atleast_1d(axes):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=MUTE, labelsize=9)
        ax.grid(axis="y", color="#dce4ea", lw=0.8)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=2))
        ax.yaxis.set_major_locator(MaxNLocator(5))
    return fig, np.atleast_1d(axes)


def finish(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    tmp.replace(path)


def lines(ax, title, series, labels=None, span=False):
    for _i, (values, color, style) in enumerate(series):
        x = np.arange(1, len(values) + 1)
        ax.plot(
            x,
            [np.nan if v is None else v for v in values],
            color=color,
            lw=2,
            ls=style,
            marker="o" if len(values) <= 16 else None,
            ms=4,
        )
    if span:
        ax.axvspan(20, 30, color="#00867c", alpha=0.09)
        ax.set_xticks([1, 20, 40, 60, 80, 100, 120])
    elif labels:
        ax.set_xticks(
            x,
            labels,
            rotation=30 if len(labels) > 5 else 0,
            ha="right" if len(labels) > 5 else "center",
        )
    else:
        ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    ax.set_title(title, loc="left", fontweight="bold", color=INK, fontsize=11)


def save_loss(result):
    """One live chart per run, including incomplete trials and seed replicas."""
    folder = Path(result["folder"])
    hist = result["history"]
    row = dict(result, done=len(hist))
    phase = {
        "screen": "Fase 1 · selezione",
        "search": "Fase 2 · ricerca",
        "final": "Fase 3 · training finale",
    }
    c = row["config"]
    fig, ax = plt.subplots(figsize=(13.5, 5.5))
    fig.subplots_adjust(left=0.077, right=0.975, bottom=0.24, top=0.76)
    fig.text(
        0.045,
        0.911,
        phase[c["phase"]] + "   /   Loss per epoca",
        fontsize=16,
        weight="bold",
        color=INK,
    )
    fig.text(0.045, 0.843, label(row), fontsize=9.5, color=INK)
    epochs = [x["epoch"] for x in hist]
    best = result["best_epoch"]
    low = min(hist, key=lambda x: x["loss_val"])
    ax.grid(axis="y", color="#dce4ea")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors=MUTE)
    for field, name, color, style in (
        ("loss", "Training · loss", COLORS[0], "-"),
        ("loss_val", "Validazione · loss_val", COLORS[1], "-"),
        ("classic_loss_val", LEGEND + " · validazione", BASE, "--"),
    ):
        ax.plot(
            epochs,
            [x[field] for x in hist],
            lw=2,
            color=color,
            ls=style,
            marker="o" if len(hist) <= 16 else None,
            ms=4,
            label=name,
        )
    ax.axvline(best, color=MUTE, lw=1.3, ls=":", label=f"Checkpoint per Recall · ep. {best}")
    ax.scatter(
        [low["epoch"]],
        [low["loss_val"]],
        s=64,
        color=COLORS[1],
        edgecolor="white",
        zorder=5,
        label=f"Minimo loss_val · {low['loss_val']:.4f} (ep. {low['epoch']})",
    )
    ax.set_xlim(0.8, len(hist) + 0.2)
    if len(hist) <= 16:
        ax.set_xticks(epochs)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(10, integer=True))
    ax.set_xlabel("Epoca", color=MUTE)
    ax.set_ylabel("Entropia incrociata (nat)", color=MUTE)
    fig.legend(
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=9,
        labelcolor=INK,
        bbox_to_anchor=(0.5, 0.015),
    )
    finish(fig, folder / "grafici" / "loss.png")
    fields = ("epoch", "loss", "loss_val", "classic_loss_val", "score", "lr")
    tmp = folder / "loss.csv.tmp"
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(hist)
    tmp.replace(folder / "loss.csv")


def recall_pages(metrics):
    yield "", ("8", "16", "32")
    if all(str(k) in metrics for k in LARGE_KS):
        yield "-top32-64-90", tuple(map(str, LARGE_KS))


def compare(ranked, out, title, target=None):
    """Page by four models to keep every training legend readable."""
    out.mkdir(exist_ok=True, parents=True)
    with (out / "confronto.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "configurazione",
                "epoca",
                "loss",
                "loss_val",
                "classic_loss_val",
                "lr",
                "secondi",
                "score",
                "classico",
                "delta_pp",
                *[f"{method}_recall@{k}" for k in PANEL_KS for method in ("net", "classic")],
            ]
        )
        histories = []
        for r in ranked:
            hist = read(Path(r["folder"]) / "metrics.json")["history"][:target]
            histories.append(hist)
            for x in hist:
                base = x["panel"]["classic"]["score"]
                writer.writerow(
                    [
                        label(r),
                        x["epoch"],
                        x["loss"],
                        x.get("loss_val"),
                        x.get("classic_loss_val"),
                        x["lr"],
                        x["seconds"],
                        x["score"],
                        base,
                        100 * (x["score"] - base),
                        *[
                            x["panel"][method].get(str(k), {}).get("avg")
                            for k in PANEL_KS
                            for method in ("net", "classic")
                        ],
                    ]
                )
    for start in range(0, len(ranked), 4):
        rows = ranked[start : start + 4]
        histories_page = histories[start : start + 4]
        if all("loss_val" in h[0] for h in histories_page):
            fig, axes = canvas(
                title + "   /   Loss per epoca",
                "Entropia incrociata in nat · valori inferiori sono migliori · classico sul pannello di validazione",
                rows,
                2,
            )
            for ax, key, name in zip(
                axes,
                ("loss", "loss_val"),
                ("Training · loss", "Validazione · loss_val"),
                strict=False,
            ):
                series = [
                    ([x[key] for x in hist], col, "-")
                    for hist, col in zip(histories_page, COLORS, strict=False)
                ]
                if key == "loss_val":
                    longest = max(histories_page, key=len)
                    series.insert(0, ([x["classic_loss_val"] for x in longest], BASE, "--"))
                lines(ax, name, series)
                ax.set_xlabel("Epoca")
                ax.yaxis.set_major_formatter("{x:.4f}")
            finish(fig, out / f"loss-{1 + start // 4:02d}.png")
        for mode in ("media", "20-30", "81-120"):
            for suffix, keys in recall_pages(histories_page[0][0]["panel"]["net"]):
                fig, axes = canvas(
                    f"{title}   /   Recall per epoca · {mode}",
                    "Pannello di validazione fisso   •   pallino grande = checkpoint scelto   •   "
                    "B = batch effettivo, LR = picco, AR = turni per blocco",
                    rows,
                    3,
                )
                for ax, k in zip(axes, keys, strict=False):

                    def value(x, which, k=k, mode=mode):
                        v = x["panel"][which][k]
                        return (
                            v["avg"] if mode == "media" else v["bands"][2 if mode == "20-30" else 5]
                        )

                    series = [([value(v, "classic") for v in histories_page[0]], BASE, "--")]
                    for hist, r, col in zip(histories_page, rows, COLORS, strict=False):
                        scores = [value(v, "net") for v in hist]
                        series.append((scores, col, "-"))
                        e = r["best_epoch"]
                        ax.scatter([e], [scores[e - 1]], color=col, s=42, zorder=4)
                    lines(ax, "Recall@" + k, series)
                    ax.set_xlabel("Epoca", fontsize=9)
                    if rows[0]["config"]["phase"] == "screen":
                        for at in (10, 20):
                            if len(histories_page[0]) > at:
                                ax.axvline(at, color=MUTE, alpha=0.45, ls=":")
                finish(fig, out / f"{mode}-{1 + start // 4:02d}{suffix}.png")
        fig, axes = canvas(
            title + "   /   Qualità e costo",
            "Punteggio sul pannello di validazione   •   riferimento orizzontale = classico   •   "
            "tempi comprensivi della validazione",
            rows,
            3,
        )
        for ax, field, name in zip(
            axes,
            ("parameters", "seconds", "best_epoch"),
            ("Milioni di parametri", "Secondi per epoca", "Epoca del best"),
            strict=False,
        ):
            ax.axhline(rows[0].get("panel_classic", rows[0]["classic"]), ls="--", color=BASE)
            for r, col in zip(rows, COLORS, strict=False):
                scale = 1e6 if field == "parameters" else r["done"] if field == "seconds" else 1
                ax.scatter(r[field] / scale, r.get("panel_score", r["score"]), s=68, color=col)
            ax.set_title(name, loc="left", weight="bold", color=INK, fontsize=11)
        finish(fig, out / f"costo-{1 + start // 4:02d}.png")


def detailed(rows, out, split):
    results = [read(Path(r["folder"]) / (split + ".json")) for r in rows]
    out.mkdir(parents=True, exist_ok=True)
    note = (
        "Validazione" if split == "val" else "Test finale"
    ) + "   •   Recall@K = quota degli 8 esperti attivi compresa nei primi K per strato"
    dimensions = {
        "h": ("Turni futuri · fascia evidenziata +20…30", None),
        "common": ("Stesse origini con 120 turni disponibili", None),
        "window": (
            "Un unico insieme di esperti per finestra · durata in turni",
            ["10", "40", "120"],
        ),
        "layer": ("Strato di Qwen4 · numerazione da 1", None),
        "domain": ("Dominio", ["Chat", "Codice", "Matematica"]),
        "age": (
            "Cold start · turni precedenti disponibili",
            ["0", "1–4", "5–16", "17–64", "65–128", "129+"],
        ),
        "bands": ("Distanza futura in turni", BAND_LABELS),
    }
    with (out / "recall.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "configurazione",
                "K",
                "turno",
                "rete",
                "classico_doppio_decadimento",
                "lfu128",
                "denominatore",
            ]
        )
        for r, values in zip(rows, results, strict=False):
            for k in (x for x in values["net"] if x.isdigit()):
                for h in range(120):
                    writer.writerow(
                        [
                            label(r),
                            k,
                            h + 1,
                            *[values[a][k]["h"][h] for a in ("net", "classic", "lfu128")],
                            values["net"]["observations"][h],
                        ]
                    )
    for field, (title, ticks) in dimensions.items():
        for suffix, keys in recall_pages(results[0]["net"]):
            fig, axes = canvas(title, note, rows, 3, True)
            for ax, k in zip(axes, keys, strict=False):
                series = [
                    (results[0][m][k][field], col, ls)
                    for m, col, ls in (("classic", BASE, "--"), ("lfu128", MUTE, ":"))
                ]
                series += [
                    (v["net"][k][field], col, "-") for v, col in zip(results, COLORS, strict=False)
                ]
                lines(ax, "Recall@" + k, series, ticks, field in ("h", "common"))
            finish(fig, out / f"{field}{suffix}.png")
    ks = sorted([k for k in results[0]["net"] if k.isdigit()], key=int)
    fig, axes = canvas(
        "Quanti esperti precaricare per strato?",
        note + "   •   asse orizzontale = K",
        rows,
        3,
        True,
    )
    for ax, band in zip(axes, (0, 2, 5), strict=False):

        def curve(v, m, band=band):
            return [v[m][k]["bands"][band] for k in ks]

        series = [
            (curve(results[0], "classic"), BASE, "--"),
            (curve(results[0], "lfu128"), MUTE, ":"),
        ]
        series += [(curve(v, "net"), col, "-") for v, col in zip(results, COLORS, strict=False)]
        lines(ax, "Turni +" + BAND_LABELS[band], series, ks)
    finish(fig, out / "budget.png")
    for suffix, keys in recall_pages(results[0]["net"]):
        fig, axes = canvas(
            "Vantaggio rispetto al classico · punti percentuali",
            note + "   •   linea di riferimento a zero",
            rows,
            3,
        )
        for ax, k in zip(axes, keys, strict=False):

            def diff(v, k=k):
                return [
                    None if x is None else 100 * (x - y)
                    for x, y in zip(v["net"][k]["h"], v["classic"][k]["h"], strict=False)
                ]

            lines(
                ax,
                "Δ Recall@" + k,
                [([0] * 120, BASE, "--")]
                + [(diff(v), col, "-") for v, col in zip(results, COLORS, strict=False)],
                span=True,
            )
            ax.yaxis.set_major_formatter("{x:+.2f}")
        finish(fig, out / f"vantaggio{suffix}.png")
    if split != "val":
        return
    timings = [read(Path(r["folder"]) / "latency.json") for r in rows]
    if all(timings):
        for k in LARGE_KS:
            if k != 32 and not all(str(k) in t.get("by_k", {}) for t in timings):
                continue
            values = [t.get("by_k", {}).get(str(k), t) for t in timings]
            labels = list(values[0]["net"])
            fig, axes = canvas(
                f"Latenza della selezione Top {k} · batch 1",
                "Millisecondi su input in memoria · senza trasferire pesi · il classico riutilizza la stessa classifica",
                rows,
                2,
            )
            for ax, stat in zip(axes, ("p50", "p95"), strict=False):
                base = float(np.median([v["classic"][stat] for v in values]))
                series = [([base] * len(labels), BASE, "--")]
                series += [
                    ([v["net"][h][stat] for h in labels], col, "-")
                    for v, col in zip(values, COLORS, strict=False)
                ]
                lines(ax, stat.upper() + " · orizzonte in turni", series, labels)
                ax.yaxis.set_major_formatter("{x:.2f} ms")
            finish(fig, out / ("latenza.png" if k == 32 else f"latenza-top{k}.png"))
    probes = [read(Path(r["folder"]) / "probes.json") for r in rows]
    for suffix, keys in recall_pages(probes[0]["standard"]["net"]):
        fig, axes = canvas(
            "Contributo degli ingressi · mascheramento in validazione",
            "Stessi pesi e stesse origini · profilo di training sempre visibile · classico con lo stesso storico della rete",
            rows,
            3,
        )
        for ax, k in zip(axes, keys, strict=False):

            def ablation(v, m, k=k):
                return [v[field][m][k]["avg"] for field in (*ABLATIONS, "standard")]

            series = [(ablation(probes[0], "classic"), BASE, "--")]
            series += [
                (ablation(v, "net"), col, "-") for v, col in zip(probes, COLORS, strict=False)
            ]
            lines(ax, "Recall@" + k, series, ["Nessuno", "Storico", "MTP", "Entrambi"])
        finish(fig, out / f"prova-ingressi{suffix}.png")
    for prefix, title in (
        ("storico", "Storico disponibile"),
        ("cicli", "Cicli MTP precedenti"),
        ("MTP", "Profondità MTP"),
        ("prima", "Disponibilità del genitore"),
    ):
        fields = [key for key in probes[0] if key.startswith(prefix)] + ["standard"]
        ticks = [key.split()[-1] for key in fields[:-1]] + [
            {"storico": "200", "cicli": "50", "MTP": "4", "prima": "dopo"}[prefix]
        ]
        if prefix == "prima":
            ticks = ["prima", "dopo"]
        for suffix, keys in recall_pages(probes[0]["standard"]["net"]):
            fig, axes = canvas(
                title,
                "Stesso pannello di validazione   •   si varia un solo ingresso per volta",
                rows,
                3,
                True,
            )
            for ax, k in zip(axes, keys, strict=False):

                def curve(v, m, k=k, fields=fields):
                    return [v[field][m][k]["avg"] for field in fields]

                series = [
                    (curve(probes[0], "classic"), BASE, "--"),
                    (curve(probes[0], "lfu128"), MUTE, ":"),
                ]
                series += [
                    (curve(v, "net"), col, "-") for v, col in zip(probes, COLORS, strict=False)
                ]
                lines(ax, "Recall@" + k, series, ticks)
            finish(fig, out / f"prova-{prefix}{suffix}.png")
