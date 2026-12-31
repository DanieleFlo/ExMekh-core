"""Plot a partial Q8 trial and the two baselines on the same validation split."""
import json
from pathlib import Path
import sys
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

def chart(root):
    root=Path(root)
    def read(key):
        return json.loads((root/(key+".json")).read_text())
    n=read("run")["split"]["val"]
    fig,axes=plt.subplots(1,2,figsize=(13,4.6),layout="constrained")
    fig.suptitle(f"Q8_0  ·  {n:,} origini di validation  ·  zona evidenziata da +20 a +30".replace(",","."),
                 color="#142D44",fontsize=14,fontweight="bold")
    for ax,k in zip(axes,(8,16)):
        key=f"model@{k}"
        ax.axvspan(20,30,color="#00867C",alpha=.09)
        for tag,label,color,style in [("validation","Rete Q8","#007F72","-"),
                                     ("previous","Rete Q6 precedente","#44537F","--"),
                                     ("classic","Classico","#CA561C","-")]:
            m=read(tag)[key]
            ax.plot(range(1,41),m["per_horizon"],style,lw=2.2,color=color,
                    label=f"{label}  ·  {m['r20_30']:.2%}".replace(".",","))
        ax.set_title(f"Recall@{k}",loc="left",color="#142D44",fontweight="bold")
        ax.set_xlabel("Token futuri")
        ax.set_xticks([1,5,10,15,20,25,30,35,40])
        ax.spines[:].set_visible(False)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
        ax.grid(axis="y",alpha=.20)
        ax.legend(frameon=False,fontsize=9,loc="upper right")
    out=Path(__file__).resolve().parent/("prova_q8_"+root.name+".png")
    fig.savefig(out,dpi=130)
    plt.close(fig)
    print(out)

if __name__=="__main__":
    chart(sys.argv[1])
