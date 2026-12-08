"""Generate the five figures from a completed run's CSVs and recorded flights."""
import csv
import gzip
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
import numpy as np

from robustness import MODELS, OUTCOMES, SEEDS, VELOCITIES, WINDS

COLORS = ("#416584", "#c16a30", "#087e76")
WIND_LABELS = ["Calm", "Interm.\nleft", "Interm.\nright", "Constant\nleft", "Constant\nright"]


def read_rows(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def trajectory_cases(directory):
    with gzip.open(directory / "trajectories/flights.jsonl.gz", "rt") as f:
        flights = [r for line in f if (r := json.loads(line))["experiment"] == "wind"
                   and r["group"] == "held-out" and r["seed"] == 42]
    indexed = {(r["model"], r["wind"], r["x"], r["height"]): r for r in flights}
    winds = list(WINDS)
    # Stable example order; same start and wind for the three models where available.
    cases = []
    for r in flights:
        if r["model"] == "V11" and r["wind"] in winds[1:3]:
            trio = [indexed[m, r["wind"], r["x"], r["height"]] for m in MODELS]
            if r["outcome"] == "Soft Landing" and all(t["outcome"] != "Soft Landing" for t in trio[:2]):
                cases = trio
                break
    if not cases:
        cases = [indexed[m, winds[1], -3, 3] for m in MODELS]
    strong = [r for r in flights if r["model"] == "V11" and r["wind"] in winds[3:] and r["feasible"]]
    cases.append(next((r for r in strong if r["outcome"] != "Soft Landing"), strong[0]))
    return cases


def plot_results(directory):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "font.size": 11, "axes.titlelocation": "left"})
    out = directory / "figures"
    out.mkdir(exist_ok=True)
    rows = [r for r in read_rows(directory / "metrics.csv") if r["group"] == "held-out"]
    lookup = {(r["experiment"], r["model"], r["condition"]): r for r in rows}
    def save(fig, name):
        fig.savefig(out / (name+".png"), dpi=180, bbox_inches="tight")
        plt.close(fig)
    def axis(ax):
        ax.set_ylim(0, 100)
        ax.set_ylabel("Landing success (%)")
        ax.grid(axis="y", alpha=.18)
    x = np.arange(5)
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    for model, color in zip(MODELS, COLORS):
        scores = [float(lookup["velocity", model, str(v)]["success_pct"]) for v in VELOCITIES]
        ax.plot(VELOCITIES, scores, "o-", label=model, color=color)
    axis(ax)
    ax.set(xticks=VELOCITIES, xlabel="Initial horizontal velocity")
    ax.legend(frameon=False,ncols=3)
    save(fig,"01-initial-velocity")
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for i,(model,color) in enumerate(zip(MODELS,COLORS)):
        scores=[float(lookup["wind",model,w]["success_pct"]) for w in WINDS]
        ax.bar(x+(i-1)*.25,scores,.24,color=color,label=model)
    axis(ax)
    ax.set_xticks(x,WIND_LABELS)
    ax.legend(frameon=False,ncols=3)
    save(fig,"02-wind")
    fig, axes = plt.subplots(1,3,figsize=(12,4.4),sharey=True,layout="constrained")
    for ax,model in zip(axes,MODELS):
        bottom=np.zeros(5)
        for outcome,color in zip(list(OUTCOMES.values())[:-1],["#087e76","#52789b","#c16a30","#ae5367","#beb8aa"]):
            rate=np.array([100*int(lookup["wind",model,w][outcome])/int(lookup["wind",model,w]["trials"]) for w in WINDS])
            ax.bar(x,rate,bottom=bottom,label=outcome,color=color)
            bottom+=rate
        ax.set(xticks=x,xticklabels=WIND_LABELS,title=model,ylim=(0,100))
        ax.tick_params(axis="x",labelsize=8)
    axes[0].set_ylabel("Share of flights (%)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside upper center",ncols=5,fontsize=9)
    save(fig,"03-failure-distribution")
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained",sharey=True)
    seed_rows=[]
    for col,(experiment,conditions) in enumerate([("velocity",VELOCITIES),("wind",WINDS)]):
        raw=[r for r in read_rows(directory/f"{experiment}_results.csv") if r["group"]=="held-out"]
        for row,model in enumerate(MODELS[1:]):
            ax=axes[row,col]
            for j,c in enumerate(conditions):
                rates=[]
                for k,s in enumerate(SEEDS):
                    part=[r for r in raw if r["model"]==model and int(r["seed"])==s and
                          (r["wind"] if experiment=="wind" else int(r["vx"]))==c]
                    rate=100*sum(r["outcome"]=="Soft Landing" for r in part)/len(part)
                    rates.append(rate)
                    ax.scatter(j+(k-2)*.06,rate,s=22,color=f"C{k}",label=str(s) if j==0 else None)
                ax.errorbar(j+.21,mean(rates),yerr=stdev(rates),fmt="D",ms=4,color="#253747",capsize=3)
                seed_rows.append([experiment,model,c,*rates,mean(rates),stdev(rates)])
            ax.set(xticks=x,xticklabels=WIND_LABELS if col else VELOCITIES,
                   title=f"{model} / "+("wind" if col else "initial velocity"),ylim=(-20,125))
            ax.grid(axis="y",alpha=.18)
            if not col: ax.set_ylabel("Landing success (%)")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside upper center",ncols=5,title="Seed      (diamond and whiskers: mean ± sample SD)")
    with (directory/"seed_rates.csv").open("w",newline="") as f:
        writer=csv.writer(f, lineterminator="\n")
        writer.writerow(["experiment","model","condition",*SEEDS,"mean_pct","sample_sd_pct"])
        writer.writerows(seed_rows)
    save(fig,"04-seeds")
    cases=trajectory_cases(directory)
    fig,axes=plt.subplots(2,2,figsize=(9,6),layout="constrained")
    for ax,r in zip(axes.flat,cases):
        states=[r["ticks"][0]["state"]]+[t["next_state"] for t in r["ticks"]]
        xs,hs=zip(*[(s[0],s[1]) for s in states])
        ax.plot(xs,hs,".-",color=COLORS[MODELS.index(r["model"])])
        ax.scatter(xs[0],hs[0],marker="s",facecolors="white",edgecolors="black",zorder=3)
        ax.scatter(xs[-1],hs[-1],marker="x",color="black",zorder=3)
        ax.plot([-1,1],[0,0],lw=5,color="#61716d",solid_capstyle="butt")
        ax.set(title=f'{r["model"]} · {r["wind"]}\n{r["outcome"]}',xlabel="Horizontal position",ylabel="Height")
        ax.grid(alpha=.16)
    fig.suptitle("Seed 42 flights    □ start     × finish     ▬ landing pad",fontsize=12)
    save(fig,"05-trajectories")
    (directory/"trajectories/examples.json").write_text(json.dumps(cases,indent=2)+"\n")


if __name__ == "__main__":
    import sys
    plot_results(Path(sys.argv[1]))
