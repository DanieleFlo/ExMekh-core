"""Figures for the two-stage search. Ranking always follows validation."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter, MaxNLocator

from .report import ROOT, INK, TEAL, ORANGE, GRAY, read


def family(c):
    return f"{c['mixer']} / {c['head']}" + (" · senza prior" if not c['prior'] else "")


def table_rows(root, phase):
    folder = root/phase
    diag = folder/"diagnostics.json"
    timings = read(diag)["latency"] if diag.exists() else {}
    rows = []
    for i,r in enumerate(read(folder/"ranking.json"),1):
        c = r["candidate"]
        key = c["name"]
        test = folder/key/"test.json"
        m = read(test) if test.exists() else {}
        rows.append(dict(position=i, **c, parameters=r["parameters"], epochs=r["epochs"],
                         best_epoch=r["best_epoch"],seconds=r["seconds"],score_val=r["score"],
                         val20_30=r["r20_30"],test20_30=m.get("model@8",{}).get("r20_30"),
                         test1_40=m.get("model@8",{}).get("r1_40"),
                         test16_20_30=m.get("model@16",{}).get("r20_30"),
                         median40_ms=timings.get(key,{}).get("40",{}).get("median_ms")))
    with (folder/"ranking.csv").open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows


def dashboard(name):
    root = ROOT/"risultati"/name
    export = ROOT/"grafici"/name
    export.mkdir(exist_ok=True,parents=True)
    pilot = table_rows(root,"pilot")
    final = root/"full"
    figures = []

    def finish(fig,stem):
        fig.savefig(export/f"{stem}.png",dpi=145,bbox_inches="tight")
        figures.append(fig)
        plt.close(fig)

    with plt.rc_context({"font.size":10, "text.color":INK, "axes.labelcolor":INK,
                         "axes.spines.top":False, "axes.spines.right":False,
                         "axes.spines.left":False, "axes.spines.bottom":False,
                         "axes.titleweight":"bold", "axes.titlelocation":"left",
                         "axes.titlepad":14, "xtick.color":GRAY, "ytick.color":GRAY,
                         "axes.grid":True, "grid.alpha":.18, "legend.frameon":False}):
        order = list(dict.fromkeys(family(c) for c in pilot))[::-1]
        fig, (a,b) = plt.subplots(1,2,figsize=(13,6.6),layout="constrained",
                                  gridspec_kw={"width_ratios":[1.25,1]})
        markers = [("c3",GRAY,"o"),("c8",INK,"D"),("o10",TEAL,"s"),("f30",ORANGE,"*"),("f8","#9266a8","^")]
        for tag,color,mark in markers:
            subset = [r for r in pilot if r["name"].endswith("_"+tag)]
            if not subset:
                continue
            c = subset[0]
            key = f'{c["schedule"]} · {c["lr"]:.4f}'
            a.scatter([r["score_val"] for r in subset],[order.index(family(r)) for r in subset],
                      c=color,marker=mark,s=45,label=key)
            metrics = read(root/"pilot"/c["name"]/"metrics.json")
            b.plot([x["epoch"] for x in metrics["history"]],[x["lr"] for x in metrics["history"]],
                   color=color,label=key,marker=mark,ms=4)
        a.set_yticks(range(len(order)),order)
        a.set_title(f"Pilota · {len(pilot)} configurazioni")
        a.xaxis.set_major_formatter(PercentFormatter(1,decimals=1))
        a.xaxis.set_major_locator(MaxNLocator(5))
        a.set_xlabel("Punteggio di validation sui 40 orizzonti")
        b.set_title("Learning rate · fine epoca")
        b.set_xlabel("Epoca del miglior candidato di ciascun gruppo")
        b.ticklabel_format(axis="y",style="sci",scilimits=(-3,-3))
        b.legend()
        finish(fig,"ricerca")
        if not (final/"selected.json").exists():
            return figures
        rows = table_rows(root,"full")
        if any(c["test20_30"] is None for c in rows):
            return figures
        baseline = read(final/"classic.json")["test"]
        old_path = ROOT/"risultati"/"q6_01"/"full"/"summary.json"
        old = read(old_path)["test"] if old_path.exists() else None
        fig,(a,b) = plt.subplots(1,2,figsize=(13,5.6),layout="constrained",sharey=True)
        y = np.arange(len(rows))
        for ax, metric, title in ((a,"score_val","Selezione · validation"),(b,"test20_30","Test · Recall@8 tra +20 e +30")):
            values = np.array([c[metric] for c in rows])*100
            ax.scatter(values,y,c=[TEAL]+[INK]*(len(rows)-1),s=53)
            for x,i in zip(values,y):
                ax.annotate(f"{x:.3f}%",(x,i),xytext=(8,0),textcoords="offset points",va="center",fontsize=9)
            ax.set_title(title)
            ax.set_ylim(len(rows)-.5,-.5)
            if ax==b and old:
                ax.axvline(old["model@8"]["r20_30"]*100,ls="--",color=GRAY,label="gate32 precedente")
                ax.legend(loc="upper left",bbox_to_anchor=(0,-.08))
            ax.margins(x=.28)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=2))
        a.set_yticks(y,[f"{i+1}   {r['name']}" for i,r in enumerate(rows)])
        finish(fig,"finaliste")
        best = rows[0]["name"]
        curve = read(final/best/"test.json")
        fig, axes = plt.subplots(1,2,figsize=(13,4.6),layout="constrained")
        for ax,k in zip(axes,(8,16)):
            x = np.arange(1,41)
            ax.axvspan(20,30,color=TEAL,alpha=.09)
            for c in rows[1:]:
                ys = read(final/c["name"]/"test.json")[f"model@{k}"]["per_horizon"]
                ax.plot(x,ys,color="#aabfc6",alpha=.7,lw=.8)
            series = [(curve[f"model@{k}"],"Vincitrice",TEAL,"-"),
                      (baseline[f"classic@{k}"],"Classico",ORANGE,"-")]
            if old:
                series.append((old[f"model@{k}"],"gate32",GRAY,"--"))
            for line,title,color,style in series:
                ax.plot(x,line["per_horizon"],color=color,ls=style,lw=2.2,
                        label=f"{title} · {line['r20_30']:.2%} a +20…30")
            ax.set_title(f"Test · Recall@{k}")
            ax.set_xticks([1,5,10,15,20,25,30,35,40])
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            ax.set_xlabel("Orizzonte in token")
            ax.legend(fontsize=9,loc="upper right")
        finish(fig,"orizzonti")
        fig, axes = plt.subplots(1,2,figsize=(13,4.4),layout="constrained")
        for j,c in enumerate(rows):
            hist = read(final/c["name"]/"metrics.json")["history"]
            for ax,key in zip(axes,("score","loss")):
                ax.plot([e["epoch"] for e in hist],[e[key] for e in hist],
                        color=TEAL if j==0 else GRAY,linewidth=2.6 if j==0 else 1,
                        alpha=1 if j==0 else .5,zorder=3 if j==0 else 1)
        for ax,title in zip(axes,("Validation · pannello fisso","Training · cross entropy")):
            ax.set_title(title)
            ax.axvline(rows[0]["best_epoch"],ls=":",color=ORANGE,label="Checkpoint vincitore")
            ax.set_xlabel("Epoca")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.legend()
        axes[0].yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
        finish(fig,"training")
        if (final/"diagnostics.json").exists():
            d = read(final/"diagnostics.json")
            layers = np.array(d["paired"]["by_layer"])
            fig, axes = plt.subplots(1,2,figsize=(13,5.3),layout="constrained")
            for ax,i,label in zip(axes,(2,1),("classico","gate32")):
                gap = (layers[0]-layers[i]).T*100
                limit = np.abs(gap).max()
                mesh = ax.imshow(gap,cmap="BrBG",vmin=-limit,vmax=limit,aspect="auto",
                                 extent=(.5,40.5,39.5,-.5),interpolation="nearest")
                ax.grid(False)
                ax.set_title(f"Recall@8 · vincitrice meno {label}")
                ax.set_xticks([1,5,10,15,20,25,30,35,40])
                ax.set_yticks([0,5,10,15,20,25,30,35,39])
                ax.set_xlabel("Orizzonte in token")
                ax.set_ylabel("Layer MoE")
                fig.colorbar(mesh,ax=ax,label="Punti percentuali")
            finish(fig,"layer")
    return figures
