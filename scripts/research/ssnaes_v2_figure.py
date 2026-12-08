"""Create the scientific microtrajectory comparison from committed reference data."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

from dcn4_city import read  # noqa: E402
from ssnaes_v2_common import OUT  # noqa: E402


def render(out):
    target=out/"certified-microtrajectory.svg"
    if target.exists():
        return
    source=read(out/"reference-diagnostics.json")
    groups=source["groups"]
    colors=("#1d4ed8","#0e806c","#a44923")
    fig, (left,right)=plt.subplots(1,2,figsize=(9.4,3.55),gridspec_kw={"width_ratios":[1.45,1.]})
    for color,name in zip(colors,("cert-15","space-14","space-12"),strict=True):
        data=groups[f"micro-{name}"]
        rows=[x for x in data["witness"] if not x["role"].endswith("inflight")]
        displacements=[x["shift_m"]*1e3 for x in rows]
        left.loglog(displacements,[x["raw_energy"] for x in rows],"-o",c=color,label=name)
        left.loglog(displacements,[x["certified_energy"] for x in rows],"--s",c=color,alpha=.85)
    left.set_xlabel("Achieved TX displacement (mm)")
    left.set_ylabel("Full64 difference energy")
    left.set_title("Raw100K (solid) and partial certificate (dashed)",loc="left",fontsize=10)
    left.grid(True,which="major",alpha=.22)
    left.legend(frameon=False,fontsize=9)
    for rank,(c,n) in enumerate(zip(colors,("cert-15","space-14","space-12"),strict=True)):
        z=groups[f"micro-{n}"]["extra_record_diagnostic_error_reduction"]
        right.barh(rank,100.*z,color=c,height=.45)
        right.text(100.*z-2.,rank,f"{100*z:.2f}%",va="center",ha="right",color="white",fontsize=9,
                   bbox=dict(facecolor=c,edgecolor="none",pad=2))
    right.set_yticks(range(3),["cert-15","space-14","space-12"])
    right.invert_yaxis()
    right.set_xlim(0,102)
    right.set_xlabel("Decrease in discrepancy energy (%)")
    right.set_title("Removing the matched extra-record term\nfrom the error decomposition",loc="left",fontsize=10)
    right.grid(True,axis="x",alpha=.22)
    for axis in (left,right):
        axis.spines[["right","top"]].set_visible(False)
    fig.tight_layout(pad=1.1)
    fig.savefig(target,bbox_inches="tight",metadata={"Date":None})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    render(p.parse_args().out)
