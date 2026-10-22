"""Descriptive figures for the completed pilot; no statistical claims."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--replace", action="store_true", help="Regenerate this script's two figures")
args = parser.parse_args()
rows = json.loads((root / "observation_probe/episodes.json").read_text(encoding="utf-8"))
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
fig,axes = plt.subplots(1,2,figsize=(11.8,4.8),gridspec_kw={"width_ratios":[1,1.25]})
scenarios = ["uniform","delayed","reverse"]
raw,estimated = [],[]
for scenario in scenarios:
    subset = [r for r in rows if r["mode"]=="raw" and r["scenario"]==scenario]
    raw.append(np.mean([r["raw_observation_rmse_m"] for r in subset]))
    estimated.append(np.mean([r["observer_rmse_m"] for r in subset]))
x = np.arange(3)
axes[0].bar(x-.18,raw,.36,label="Position observation",color="#a54d3d")
axes[0].bar(x+.18,estimated,.36,label="Causal integration",color="#267a85")
axes[0].set_yscale("log")
axes[0].set_ylim(.005,2.5)
axes[0].set_xticks(x, ["Uniform","Delayed","Reverse"])
axes[0].set_ylabel("Mean position-estimation RMSE (m)")
axes[0].set_title("Same recorded paths: observation recovery")
axes[0].legend(frameon=False,fontsize=9,loc="upper center",bbox_to_anchor=(.5,-.10),ncol=2)
for xi,y,z in zip(x,raw,estimated):
    axes[0].text(xi-.18,y*1.10,f"{y:.2f}",ha="center",fontsize=9)
    axes[0].text(xi+.18,z*1.12,f"{z:.3f}",ha="center",fontsize=9)
policies=["current_clean_s1","current_dr_only_s1","current_rddpg_dr_s1"]
conditions=[("raw","clean","Raw / clean","#7d8995"),
            ("raw","uniform","Raw / uniform","#a54d3d"),
            ("integrated","uniform","Corrected / uniform","#267a85")]
for j,(mode,scenario,label,color) in enumerate(conditions):
    vals=[np.mean([r["J_user"] for r in rows if r["policy"]==p and r["mode"]==mode and r["scenario"]==scenario]) for p in policies]
    axes[1].bar(x+(j-1)*.25,np.array(vals)/1000,.25,label=label,color=color)
axes[1].set_xticks(x,["Clean s1","DR30 s1","RDDPG s1"])
axes[1].set_ylabel("Mean user cost (thousands)")
axes[1].set_ylim(0,62)
axes[1].set_title("Closed loop: cost depends on the policy")
axes[1].legend(frameon=False,fontsize=9,loc="upper right")
fig.text(.5,.025,"3 fixed checkpoints, 12 goals per condition. Strict final hold success: 0 / 288 episodes.\n"
         "Recovery requires a clean initial position and clean velocity. Costs include early termination; see failure rates in the report.",
         ha="center",fontsize=9,color="#444444")
fig.tight_layout(rect=[0,.20,1,1])
for suffix in ("png","svg"):
    out=root/f"pilot_findings.{suffix}"
    if out.exists() and not args.replace:
        raise FileExistsError(out)
    fig.savefig(out,dpi=180)
print(root/"pilot_findings.png")
