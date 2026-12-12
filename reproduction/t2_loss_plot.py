"""Plot the two formal training traces directly from the native logged total losses."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reproduction.t2_select import REPORT
from reproduction.pnp_diagnosis_manifest import artifact


def main():
    source=REPORT/"loss_curves.csv"
    with source.open() as stream:
        rows=list(csv.DictReader(stream))
    assert rows and {int(row["seed"]) for row in rows}=={0,1}
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["DejaVu Sans"],"font.size":9,
        "axes.spines.right":False,"axes.spines.top":False,
        "svg.fonttype":"none","pdf.fonttype":42,"legend.frameon":False})
    fig,ax=plt.subplots(figsize=(7.2,3.1))
    counts={}
    for seed,color,style in ((0,"#356697","-"),(1,"#BB792C","--")):
        selected=[row for row in rows if int(row["seed"])==seed]
        x=np.array([float(row["iter"]) for row in selected])
        y=np.array([float(row["loss"]) for row in selected])
        assert np.isfinite(x).all() and np.isfinite(y).all()
        ax.plot(x,y,color=color,linestyle=style,linewidth=.9,label=f"Seed {seed}")
        counts[str(seed)]=len(selected)
    ax.set_xlabel("Training microsteps")
    ax.set_ylabel("Native total training loss")
    ax.legend(loc="lower left",bbox_to_anchor=(0,1.02),ncol=2,borderaxespad=0)
    ax.margins(x=.01,y=.06)
    fig.subplots_adjust(left=.115,bottom=.19,right=.98,top=.83)
    fig.canvas.draw()
    fig.savefig(REPORT/"loss_curves.pdf")
    fig.savefig(REPORT/"loss_curves.svg")
    svg=REPORT/"loss_curves.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines())+"\n")
    fig.savefig(REPORT/"loss_curves.png",dpi=600)
    plt.close(fig)
    notes=dict(backend="Python matplotlib",source=artifact(source),logged_points_by_seed=counts,
        figure_question="Describe the actual native total training loss at logged microsteps for each formal seed.",
        displayed_statistic="Each seed shown separately; values are native logger window averages.",
        exclusions=0,smoothing=False,interpolation="Straight segments joining actual logged points",
        inference="Training traces describe optimization; they do not establish validation gains.",
        uncertainty="No seed aggregate or uncertainty interval is plotted.",
        layout="One plotting panel; multi-panel alignment not applicable.",
        pdf_collision_audit="Not yet audited; manual final-size inspection required.")
    (REPORT/"loss_figure_notes.json").write_text(json.dumps(notes,indent=2)+"\n")


if __name__=="__main__":
    main()
