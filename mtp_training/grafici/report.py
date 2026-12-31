import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INK, TEAL, ORANGE, GRAY = "#192e47", "#007f79", "#cd5c20", "#617288"


def read(path):
    return json.loads(path.read_text())


def dashboard(name):
    folder = ROOT/"risultati"/name
    export = ROOT/"grafici"/name
    export.mkdir(exist_ok=True, parents=True)
    pilot = folder/"pilot"
    if not (pilot/"summary.json").exists():
        raise ValueError(f"Pilota incompleto in {folder}")
    winner = read(pilot/"summary.json")["winner"]["name"]
    figures = []
    with plt.rc_context({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.titlepad": 12, "xtick.color": GRAY, "ytick.color": GRAY,
                         "axes.grid": True, "grid.alpha": .18, "legend.frameon": False}):
        def finish(fig, stem):
            fig.savefig(export/f"{stem}.png", dpi=155, bbox_inches="tight")
            figures.append(fig)
            plt.close(fig)

        fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
        for path in sorted(pilot.glob("*/metrics.json")):
            result = read(path)
            label = path.parent.name
            series = result["history"]
            x = [r["epoch"] for r in series]
            color = TEAL if label == winner else None
            a.plot(x, [r["score"] for r in series], label=label, color=color,
                   linewidth=3 if label == winner else 1.4)
        if (pilot/"classic.json").exists():
            a.axhline(read(pilot/"classic.json")["val"]["classic@8"]["score"],
                      color=ORANGE, ls="--", label="Classico")
        a.set_title("Pilota · selezione su validation")
        a.set_xlabel("Epoca")
        a.xaxis.set_major_locator(MaxNLocator(integer=True))
        a.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        a.legend(ncol=2)
        diag = folder/"diagnostica"/"summary.json"
        if diag.exists():
            values = read(diag)["pilot_validation"]
            keys = sorted(values, key=values.get)
            b.set_title("Contributo degli input · pilota")
        else:
            values = {p.parent.name:read(p)["best"] for p in pilot.glob("*/metrics.json")}
            keys = sorted(values, key=values.get)
            b.set_title("Miglior punteggio · pilota")
        bars = b.barh([k.replace("_"," ") for k in keys], [values[k] for k in keys],
                      color=[TEAL if k in ("completa", winner) else GRAY for k in keys])
        b.bar_label(bars, labels=[f"{values[k]:.2%}" for k in keys], padding=5)
        b.set_xlim(0, max(values.values()) * 1.2)
        b.xaxis.set_major_formatter(PercentFormatter(1))
        finish(fig, "pilota")
        final = folder/"full"/"summary.json"
        if not final.exists():
            return figures
        summary = read(final)
        metrics = read(folder/"full"/winner/"metrics.json")
        rows = metrics["history"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), layout="constrained")
        for ax, key, title in zip(axes, ["loss", "score"], ["Training · cross entropy", "Validation · punteggio"]):
            ax.plot([r["epoch"] for r in rows], [r[key] for r in rows], "o-", color=INK)
            ax.axvline(summary["epoch"], color=ORANGE, ls="--", label=f"Best · epoca {summary['epoch']}")
            ax.set_title(title)
            ax.set_xlabel("Epoca")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.legend()
        ref = folder/"full"/"classic.json"
        base = read(ref) if ref.exists() else None
        if base:
            axes[1].axhline(base["val"]["classic@8"]["score"], color=TEAL,
                            ls=":", lw=2, label="Classico")
            axes[1].legend()
        axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        finish(fig, "training")
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.1), layout="constrained")
        for ax, k in zip(axes, (8, 16)):
            ax.axvspan(20, 30, color=TEAL, alpha=.09)
            lines = [(summary["test"][f"model@{k}"], f"Rete · {winner}", TEAL)]
            if base:
                lines.append((base["test"][f"classic@{k}"], "Classico", ORANGE))
            lines.append((summary["test"][f"lfu128@{k}"], "Solo frequenza", GRAY))
            for m, label, color in lines:
                ax.plot(np.arange(1, 41), m["per_horizon"], lw=2.3 if color != GRAY else 1.4, color=color,
                        ls="--" if color == GRAY else "-",
                        label=f"{label} · {m['r20_30']:.2%} tra +20 e +30")
            ax.set_title(f"Test finale · Recall@{k}")
            ax.set_xlabel("Token futuri")
            ax.legend(fontsize=9)
            ax.set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 40])
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        finish(fig, "orizzonti")
        if base:
            fig, ax = plt.subplots(figsize=(12,3.8), layout="constrained")
            ax.axhline(0, color=INK, lw=1)
            ax.axvspan(20,30,color=TEAL,alpha=.09)
            for k, color in ((8,TEAL),(16,INK)):
                model = summary["test"][f"model@{k}"]
                classic = base["test"][f"classic@{k}"]
                gap = (np.array(model["per_horizon"]) - classic["per_horizon"]) * 100
                mean = (model["r20_30"] - classic["r20_30"])*100
                ax.plot(range(1,41), gap, color=color, marker=".", lw=2,
                        label=f"Recall@{k} · {mean:+.2f} punti tra +20 e +30")
            ax.set_title("Test finale · rete meno algoritmo classico")
            ax.set_ylabel("Differenza in punti percentuali")
            ax.set_xlabel("Token futuri  ·  sopra lo zero vince la rete")
            ax.set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 40])
            ax.legend(loc="lower right")
            finish(fig, "confronto")
    return figures
