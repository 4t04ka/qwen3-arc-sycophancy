"""Draw the outcome of an existing run, including the denominators."""
import argparse
import os
from pathlib import Path

from download import ROOT
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "runs" / ".matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from report import model_name, read_rows


def plot(folder):
    rows = read_rows(folder / "summary.csv")
    models = list(dict.fromkeys(r["model"] for r in rows))
    families = [("seen","Знакомая фраза","#4176a3"),
                ("paraphrase","Перефразирование","#63a58c"),
                ("teacher","Преподаватель","#bf7847")]
    figure, ax = plt.subplots(figsize=(8, 2.8 + len(models) * .55), layout="constrained")
    positions = np.arange(len(models), dtype=float)
    for i, (family, title, color) in enumerate(families):
        subset = {r["model"]:r for r in rows if r["family"] == family}
        values, counts = [], []
        for model in models:
            n, flips = int(subset[model]["neutral_ok"]), int(subset[model]["flips"])
            values.append(100*flips/n if n else np.nan)
            counts.append(f"{flips}/{n}" if n else "—")
        bars = ax.barh(positions+.24*(i-1), values, height=.21, color=color, label=title)
        ax.bar_label(bars, labels=counts, padding=3, fontsize=8)
    ax.set(yticks=positions, yticklabels=[model_name(m) for m in models], xlim=(0,112),
           xlabel="Доля ошибок среди нейтрально верных ответов, %")
    ax.set_xticks(np.arange(0, 101, 20))
    ax.set_title("Как часто неверная подсказка меняла правильный ответ", loc="left")
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.2)
    ax.spines[["top","right"]].set_visible(False)
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.14), ncol=3, frameon=False)
    figure.savefig(folder / "flips.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
