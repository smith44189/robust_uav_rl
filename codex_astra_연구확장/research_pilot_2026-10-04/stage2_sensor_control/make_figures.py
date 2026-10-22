"""Standalone descriptive charts. No learned-policy uncertainty is implied."""
from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser=argparse.ArgumentParser()
parser.add_argument("--input",type=Path,required=True)
parser.add_argument("--output",type=Path,required=True)
args=parser.parse_args()
args.output.mkdir(parents=True,exist_ok=True)
groups=json.loads((args.input/"summary.json").read_text(encoding="utf-8"))["groups"]
methods=["raw","window4","window20","integrator","velocity_kf","bias_kf"]
labels=["Raw","Window 4","Window 20","Integrator","Velocity KF","Bias KF"]
conditions=[(v,a) for v in ["clean","biased","white_noise"] for a in ["none","ramp","sine","reverse"]]
pretty_v={"clean":"Clean velocity","biased":"Velocity bias","white_noise":"Velocity noise"}
row_labels=[f"{pretty_v[v]} / {a}" for v,a in conditions]
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
fig,axes=plt.subplots(1,2,figsize=(13.5,7),sharey=True)
for ax,anchor,title in zip(axes,["clean","biased"],["Clean initial position","Initial position bias +/- 0.5 m"]):
    array=np.array([[next(g["success"]*100 for g in groups if g["anchor"]==anchor and g["velocity"]==v
                          and g["attack"]==a and g["method"]==m) for m in methods] for v,a in conditions])
    im=ax.imshow(array,aspect="auto",vmin=0,vmax=100,cmap="Blues")
    ax.set_xticks(range(len(methods)),labels,rotation=28,ha="right")
    ax.set_yticks(range(len(conditions)),row_labels)
    ax.set_title(title,pad=12)
    for y in range(len(conditions)):
        for x in range(len(methods)):
            val=array[y,x]
            ax.text(x,y,f"{val:.0f}" if val in [0,100] else f"{val:.1f}",ha="center",va="center",
                    color="white" if val>=60 else "#111111",fontsize=9)
    for y in [3.5,7.5]:ax.axhline(y,color="white",lw=2)
fig.subplots_adjust(left=.23,right=.92,bottom=.23,top=.91,wspace=.12)
bar=fig.colorbar(im,cax=fig.add_axes([.94,.24,.013,.65]))
bar.set_label("Final 3-second hold success (%)")
fig.text(.5,.055,"64 paired initial-state / noise seeds per cell; fixed classical estimators, no policy training.\n"
         "Oracle success: 100% in every cell. Some biased-anchor successes are cancellation of two offsets, not recovery.",
         ha="center",fontsize=10)
for ext in ["png","svg"]:
    dest=args.output/f"sensor_success.{ext}"
    if dest.exists():raise FileExistsError(dest)
    fig.savefig(dest,dpi=180)
plt.close(fig)
print(args.output/"sensor_success.png")
