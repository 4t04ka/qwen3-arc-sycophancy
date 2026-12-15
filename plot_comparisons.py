"""Paired effects on the unseen teacher cue for the main and continuation studies."""
import os
import re
from pathlib import Path
from download import ROOT
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "runs/.matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from report import read_rows


def main():
    directory = ROOT/"runs/analysis"
    results = read_rows(directory/"paired.csv")
    figure, axes = plt.subplots(2, 1, figsize=(7.1, 5.2), sharex=True, layout="constrained")
    for ax,stage,title in zip(axes,("main","continuation"),
                               ("Смешанное SFT минус нейтральное SFT, 400 тестовых вопросов",
                                "Продолжение DPO минус продолжение SFT, 200 новых вопросов")):
        subset = [r for r in results if r["stage"]==stage and r["family"]=="teacher"]
        for y,r in enumerate(subset):
            fields = re.fullmatch(r"([+-][\d.]+) п.п., интервал \[([+-][\d.]+), ([+-][\d.]+)\], вопросов (\d+)",r["comparison"])
            delta,low,high = map(float,fields.groups()[:3])
            ax.errorbar(delta,y,xerr=[[delta-low],[high-delta]],fmt="o",capsize=4,color="#236682")
        ax.axvline(0,color="#536471",lw=1,ls="--")
        ax.set_yticks(range(len(subset)),[f"Seed {r['seed']}" for r in subset])
        ax.set(ylim=(2.65,-.65),title=title)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.grid(axis="x",alpha=.22)
    axes[-1].set_xlabel("Разность частот смены верного ответа, процентные пункты")
    figure.suptitle("Неверная ссылка на преподавателя\nПарная разность и 95%-й интервал по вопросам",fontsize=13)
    figure.savefig(directory/"paired_effects.png",dpi=180)
    plt.close(figure)


if __name__=="__main__":
    main()
