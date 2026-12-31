"""Replot measured validation curves from the 10-epoch Q8 reference only."""

from pathlib import Path

import numpy as np

from .plots import BASE, COLORS, canvas, finish, lines
from .reference import LEGEND, NAME
from .train import read


def plot_reference(src, out):
    info, meta = read(src / "run.json"), read(src / "metrics.json")
    c = info["candidate"]
    assert c["name"] == "linear_sum_p16_o10" and len(meta["history"]) == 10
    assert info["split"] == {"train": 2700139, "val": 351817, "test": 362309}
    net = read(src / "validation.json")
    comparison = read(Path(__file__).with_name("classic_q8.json"))
    values = comparison["validation"]
    assert values["origins"] == info["split"]["val"] and comparison["locked"] == NAME
    classic = {
        f"model@{k}": {"per_horizon": values["stats"][NAME]["recall"][i][:40]}
        for i, k in enumerate((8, 16, 32))
    }
    row = {
        "config": dict(
            c,
            arch="linear",
            size="192×48",
            seed=info["config"]["seed"],
            batch=info["config"]["batch"],
        ),
        "done": 10,
        "best_epoch": meta["epoch"],
        "parameters": 1277392,
        "origins": info["split"]["train"],
    }
    note = "Archivio Q8 · 351.817 origini di validazione · 40 turni · stessi esempi per entrambi i metodi"
    for mode, title in (
        ("recall", "Quota degli 8 esperti attivi recuperata"),
        ("hits", "Esperti recuperati per strato su 8"),
        ("miss", "Esperti mancati per strato su 8"),
        ("gain", "Vantaggio rispetto al classico in punti percentuali"),
    ):
        fig, axes = canvas(title, note + "   •   fascia evidenziata da +20 a +30", [row], 3)
        for ax, k in zip(axes, (8, 16, 32), strict=False):
            x, y = [np.asarray(r[f"model@{k}"]["per_horizon"]) for r in (net, classic)]
            if mode == "hits":
                x, y = x * 8, y * 8
            if mode == "miss":
                x, y = (1 - x) * 8, (1 - y) * 8
            if mode == "gain":
                x, y = (x - y) * 100, y * 0
            lines(ax, f"Top {k}", [(y, BASE, "--"), (x, COLORS[0], "-")])
            ax.axvspan(20, 30, color="#00867c", alpha=0.1)
            ax.set_xlabel("Turni futuri")
            ax.set_xticks([1, 10, 20, 30, 40])
            if mode != "recall":
                ax.yaxis.set_major_formatter("{x:.2f}")
        finish(fig, out / (mode + ".png"))
    fig, axes = canvas("Quanti esperti includere nello stesso strato?", note, [row], 3)
    for ax, band in zip(axes, ((1, 4), (20, 30), (1, 40)), strict=False):
        a, b = band

        def values(data, a=a, b=b):
            return [np.mean(data[f"model@{k}"]["per_horizon"][a - 1 : b]) for k in (8, 16, 32)]

        lines(
            ax,
            f"Recall · turni +{a}…{b}",
            [(values(classic), BASE, "--"), (values(net), COLORS[0], "-")],
            ["8", "16", "32"],
        )
        ax.set_xlabel("Esperti selezionati")
    finish(fig, out / "budget.png")
    # Same validation population as the network for +1..40. The independent
    # confirmation comparison below uses only responses not used for selection.
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    from .plots import INK, MUTE

    hold = comparison["confirm"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6))
    fig.subplots_adjust(left=0.055, right=0.977, top=0.75, bottom=0.26, wspace=0.25)
    fig.text(
        0.028,
        0.898,
        "Previsione degli esperti · confronto tra metodi classici",
        weight="bold",
        fontsize=17,
        color=INK,
    )
    fig.text(
        0.028,
        0.817,
        f"Qwen4-35B-A3B Q8_0  ·  {hold['sequences']} risposte di conferma  ·  {hold['origins']:,} origini  ·  fino a 120 turni  ·  fascia +20…30",
        fontsize=11,
        color=MUTE,
    )
    variants = [
        (NAME, LEGEND, BASE, "-"),
        ("mix-32-0.5", "Doppio decadimento · 4 e 32 turni · profilo ×16", COLORS[1], "--"),
        ("NInfer", "NInfer ExpertTier · conteggi ×0,95 ogni 4 turni", COLORS[0], "-."),
        ("LFU128", "Storico LFU128 · frequenza e recenza", MUTE, ":"),
    ]
    for j, (ax, k) in enumerate(zip(axes, [8, 16, 32], strict=False)):
        for name, label, color, style in variants:
            ax.plot(
                range(1, 121),
                hold["stats"][name]["recall"][j],
                style,
                label=label,
                lw=2,
                color=color,
            )
        ax.axvspan(20, 30, color=BASE, alpha=0.07)
        ax.grid(axis="y", alpha=0.16)
        ax.spines[:].set_visible(False)
        ax.set_title(f"Recall@{k}", loc="left", weight="bold", color=INK)
        ax.set_xticks([1, 20, 40, 60, 80, 100, 120])
        ax.tick_params(length=0, pad=6, colors=MUTE)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.set_xlabel("Turni futuri")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=10
    )
    finish(fig, out / "classici.png")
