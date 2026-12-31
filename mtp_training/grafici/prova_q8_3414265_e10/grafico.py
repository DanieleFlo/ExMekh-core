"""Plot validation results from a single Q8 run. No model or CUDA needed."""
from pathlib import Path
import json
import csv
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
def read(name):
    return json.loads((root/(name+".json")).read_text())

def pct(x):
    return f"{100*x:.2f}%".replace(".",",")

def number(n):
    return f"{n:,}".replace(",",".")

def axis(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=7,colors="#42566a",labelsize=10)
    ax.grid(axis="y",color="#dce4ea",lw=.8)
    ax.set_axisbelow(True)

def save(fig,stem):
    fig.savefig(root/(stem+".png"),dpi=155,facecolor="white")
    plt.close(fig)

ink="#132e46"
blue="#006d79"
orange="#bd4c18"
highlight="#e2eff1"
plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink,"axes.labelcolor":ink})
metrics=read("metrics")
run=read("run")
sources=[read("validation"),read("classic")]
n=run["split"]["val"]
ks=(8,16,32)
horizons=range(1,41)
fig,axes=plt.subplots(1,3,figsize=(14.5,6.45))
fig.subplots_adjust(left=.055,right=.98,bottom=.235,top=.67,wspace=.25)
fig.text(.032,.921,"Quanti esperti futuri recupera la rete?",fontsize=21,weight="bold")
fig.text(.033,.86,f"Qwen4-35B-A3B  ·  Q8_0  /  MTP4     •     {number(n)} esempi di validazione     •     Checkpoint dell’epoca {metrics['epoch']} su {len(metrics['history'])}",fontsize=11.5,color="#43576a")
handles=[Line2D([],[],color=blue,lw=2.8,label="Rete MTP4 + storico"),
         Line2D([],[],color=orange,lw=2.4,ls="--",label="Classico · frequenza e uso recente"),
         Patch(facecolor=highlight,label="Fascia da +20 a +30 token")]
fig.legend(handles=handles,loc="center left",bbox_to_anchor=(.024,.796),frameon=False,ncol=3,fontsize=11,handlelength=2.8)
with (root/"recall.csv").open("w",newline="") as out:
    table=csv.writer(out)
    table.writerow(["token_futuro"]+[f"{s}_recall_{k}" for k in ks for s in ("rete","classico")])
    for h in horizons:
        table.writerow([h]+[s[f"model@{k}"]["per_horizon"][h-1] for k in ks for s in sources])
for ax,k in zip(axes,ks):
    rows=[s[f"model@{k}"] for s in sources]
    axis(ax)
    ax.axvspan(20,30,color=highlight,zorder=-2)
    for row,color,ls in zip(rows,(blue,orange),("-","--")):
        ax.plot(horizons,row["per_horizon"],color=color,ls=ls,lw=2.4)
    ax.set_title(f"Recall@{k}",fontsize=15,loc="left",weight="bold",pad=10,color=ink)
    ax.set_xticks([1,10,20,30,40],["+1","+10","+20","+30","+40"])
    ax.set_xlim(.5,40.5)
    ax.margins(y=.10)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x*100:g}%".replace(".",",")))
    a,b=[r["r20_30"] for r in rows]
    ax.text(0,-.235,pct(a),color=blue,weight="bold",fontsize=13,transform=ax.transAxes)
    ax.text(.30,-.235,pct(b),color=orange,weight="bold",fontsize=13,transform=ax.transAxes)
    ax.text(.61,-.235,(f"{(a-b)*100:+.2f} p.p.").replace(".",","),color=ink,weight="bold",fontsize=13,transform=ax.transAxes)
fig.text(.033,.067,"Recall@K indica la quota degli 8 esperti realmente attivati per strato che rientra tra i K previsti. L’asse orizzontale indica i token in avanti.",fontsize=10.6)
fig.text(.033,.027,"Sotto ogni grafico trovi le medie da +20 a +30 token per rete e classico, seguite dalla differenza in punti percentuali (p.p.).",fontsize=10.6)
save(fig,"recall")
hist=metrics["history"]
xs=[r["epoch"] for r in hist]
fig,axes=plt.subplots(1,2,figsize=(11.9,4.6))
fig.subplots_adjust(left=.075,right=.97,bottom=.2,top=.76,wspace=.24)
fig.text(.04,.895,"Andamento dell’allenamento",fontsize=18,weight="bold")
for ax,title,key in zip(axes,["Loss di training","Recall@8 di validazione · da +20 a +30"],["loss","r20_30"]):
    axis(ax)
    ax.set_title(title,loc="left",weight="bold",pad=10,color=ink)
    ax.set_xticks(xs)
    ax.plot(xs,[r[key] for r in hist],"-o",color=blue,lw=2,ms=5)
    ax.axvline(metrics["epoch"],ls="--",color=orange,lw=1.6)
    ax.set_xlabel("Epoca")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p,metric=key: pct(x) if metric=="r20_30" else f"{x:.3f}".replace(".",",")))
fig.text(.04,.037,"La linea tratteggiata indica il checkpoint scelto sulla validazione campionata. Il grafico finale usa tutti i 40 orizzonti.",fontsize=10)
save(fig,"epoche")
