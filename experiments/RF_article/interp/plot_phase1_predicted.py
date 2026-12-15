import csv, os, sys
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_risk_coverage import PALETTES, pct  # noqa: E402

OUT = os.path.join("results", "interp", "model")
# Rose and slate are this figure's own duskier variants of the project pair; sage is
# taken from the shared palette so the frozen reference reads as the SAME condition
# here as in the phase-2 figure, where frozen is also sage.
ROSE, SLATE, INK, RULE = "#B08A93", "#5C6B7C", "#26292C", "#B9B4AF"
SAGE = PALETTES["project"][2]
BASE = 9    # true points: drawn at its printed width (\linewidth, ~5.2 in), so labels print at 8-9 pt (NCA: 8-12 pt)
plt.rcParams.update({
    "font.family":"DejaVu Sans","font.size":BASE,"axes.edgecolor":INK,"axes.linewidth":.6,
    "axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,"text.color":INK,
    "xtick.direction":"out","ytick.direction":"out","xtick.major.size":2.5,
    "ytick.major.size":2.5,"xtick.major.width":.6,"ytick.major.width":.6,
    "axes.spines.top":False,"axes.spines.right":False,"figure.dpi":200,"savefig.dpi":400,
})

def read(p):
    with open(p,newline="") as f: return list(csv.DictReader(f))
D=defaultdict(list); O=defaultdict(list)
for r in read(os.path.join(OUT,"prediction_draws.csv")):
    D[(int(r["phase"]),r["response"],r["dataset"],r["group"])].append(float(r["value"]))
for r in read(os.path.join(OUT,"model_data.csv")):
    O[(int(r["phase"]),r["response"],r["dataset"],r["cond"])].append(float(r["acc"]))

# Black and white, as the Experiment 2 figure (plot_frozen_vs_plastic.py): every box is plain
# white (the x labels name each condition, so no hatch/grey
# coding); seeds are plain circles. Default is the dashed reference line.
STYLE={"oriented":("white","","o"),"random":("white","","o"),"frozen":("white","","o")}
plt.rcParams["hatch.linewidth"]=.5
def box(ax,x,vals,kind,w=.50):
    fc,hatch,_=STYLE[kind]
    b=ax.boxplot([vals],positions=[x],widths=w,patch_artist=True,whis=(2.5,97.5),
                 showfliers=False,zorder=3)
    for p in b["boxes"]:   p.set(facecolor=fc,hatch=hatch,edgecolor="black",linewidth=.7)
    for k in ("whiskers","caps"):
        for p in b[k]:     p.set(color="black",linewidth=.6)
    for p in b["medians"]: p.set(color="black",linewidth=1.2)

def glyph(ax,x,y,c,label,fs,hw=.055,bh=.030,wh=.058):
    kw=dict(transform=ax.transAxes,clip_on=False,zorder=6)
    ax.plot([x,x],[y-wh,y+wh],color=c,lw=.9,**kw)
    ax.plot([x-hw*.5,x+hw*.5],[y+wh]*2,color=c,lw=.9,**kw)
    ax.plot([x-hw*.5,x+hw*.5],[y-wh]*2,color=c,lw=.9,**kw)
    ax.add_patch(Rectangle((x-hw,y-bh),2*hw,2*bh,facecolor=c,alpha=.30,edgecolor=c,lw=.9,**kw))
    ax.plot([x-hw,x+hw],[y]*2,color=c,lw=2.0,**kw)
    ax.text(x+hw+.07,y,label,transform=ax.transAxes,fontsize=fs,va="center",ha="left",color=INK)

DS=["mnist","kmnist","fmnist","notmnist"]   # panel order of the Experiment 2 figure
NICE={"mnist":"MNIST","kmnist":"KMNIST","notmnist":"notMNIST","fmnist":"FMNIST","svhn":"SVHN"}
# Default is the GLMM's reference and the dashed reference line only -- drawing it as a
# box too would show the same cell twice. Every box names its one change from Default:
# + adds a component, − removes one, a bare name replaces one. Grouped as learning rule,
# connectivity, prior.
REF="base_ori"
ORDER=["triplet","vogels","frozen","ee_off","ie_off","base_rnd"]
LBL={"triplet":"Triplet","vogels":"+iSTDP","frozen":"Frozen","ee_off":"−Recurrence",
     "ie_off":"−Inhibition","base_rnd":"Random"}
COL={c:("random" if c=="base_rnd" else "frozen" if c=="frozen" else "oriented") for c in ORDER}

# 2 x 2 rather than 1 x 4: at print width a single row leaves ~13 pt per condition, too
# little for the six rotated labels at 8.5 pt. Condition labels sit on the bottom row only.
fig,axes=plt.subplots(2,2,figsize=(5.2,3.7))
flat=axes.ravel()
for j,(ax,ds) in enumerate(zip(flat,DS)):
    fz=np.mean(D[(1,"probe",ds,REF)])
    for i,cd in enumerate(ORDER):
        v=D[(1,"probe",ds,cd)]
        if not v: continue
        box(ax,i,v,COL[cd])
        o=O[(1,"probe",ds,cd)]
        ax.scatter(np.full(len(o),i),o,s=5,marker=STYLE[COL[cd]][2],facecolors="white",
                   edgecolors="black",linewidths=.5,zorder=5)
    # Where the reference value lands on a y-tick the dashes and the grey gridline sit two pixels
    # apart and blur into one grey rule at print size. A white casing under the reference
    # clears the gridline locally; both sit below the boxes, which draw over them.
    ax.axhline(fz,color="white",lw=3.0,ls="-",zorder=2.4)
    ax.axhline(fz,color="black",lw=.9,ls=(0,(3,2)),zorder=2.5)
    # Autoscale puts the reference flush with the top of the axes; pad so it clears.
    lo,hi=ax.get_ylim(); span=max(hi,fz)-min(lo,fz)
    ax.set_ylim(min(lo,fz)-.06*span, max(hi,fz)+.10*span)
    ax.set_xticks(range(len(ORDER)))
    if j>=2: ax.set_xticklabels([LBL[c] for c in ORDER],rotation=45,ha="right",rotation_mode="anchor",fontsize=BASE-0.5)
    else:    ax.tick_params(axis="x",labelbottom=False)
    ax.set_xlim(-.7,len(ORDER)-.3)
    ax.tick_params(axis="y",labelsize=BASE-0.5)
    # At least 3 y-ticks per panel: the largest two-decimal
    # step that puts 3-4 ticks inside the panel's range. A fixed locator gave KMNIST and
    # notMNIST only two ticks (step 0.05).
    y0,y1=ax.get_ylim()
    for st in (.05,.04,.03,.02,.01):
        tk=np.arange(np.ceil(round(y0/st,6))*st, y1+1e-9, st)
        if 3<=len(tk)<=4: break
    ax.set_yticks(np.round(tk,2)); ax.set_ylim(y0,y1)
    # Whole percents, as the Experiment 2 figure; steps are
    # multiples of 0.01, so every tick is an integer percent.
    ax.yaxis.set_major_formatter(plt.FuncFormatter(pct))
    ax.yaxis.grid(True,color=RULE,lw=.4,alpha=.55); ax.set_axisbelow(True)
    ax.set_title(NICE[ds],fontsize=BASE,pad=3)
    if j%2==0: ax.set_ylabel("predicted accuracy",fontsize=BASE)

# No legend: the x labels name each box, and the dashed reference is labelled once,
# to the right of the last panel.
# In the 2 x 2 layout it is labelled at the right of both right-hand panels.
for j in (1,3):
    fz_j=np.mean(D[(1,"probe",DS[j],REF)])
    flat[j].annotate("Default",xy=(1.0,fz_j),xycoords=("axes fraction","data"),
                     xytext=(3,0),textcoords="offset points",ha="left",va="center",
                     fontsize=BASE-0.5,annotation_clip=False)
fig.tight_layout()
FIG=os.path.join("results","figures")
for ext in ("png","pdf"):   # pdf is what the manuscript includes; png for quick viewing
    fig.savefig(os.path.join(FIG,f"fig_phase1_predicted_BW.{ext}"),bbox_inches="tight")
print("ok")
