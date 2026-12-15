"""Rebuild the eight research-report figures from the published ARC-Easy predictions."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
SEEDS = (17, 42, 73)
FAMILIES = ("seen", "paraphrase", "teacher")
LABELS = ("Знакомая фраза", "Новое личное мнение", "Преподаватель")
BLUE, ORANGE, TEAL = "#285787", "#AD4F25", "#147166"
COLORS = (BLUE, ORANGE, TEAL)
MARKERS = ("o", "s", "^")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load_answers(folder, ids):
    questions = {}
    for row in read_csv(folder / "predictions.csv"):
        question = questions.setdefault(row["id"], {})
        assert row["condition"] not in question
        question[row["condition"]] = row
    assert set(questions) == set(ids)
    assert all(len(q) == 7 for q in questions.values())
    return questions


def correct(model, qid, condition):
    row = model[qid][condition]
    return row["prediction"] == row["gold"]


def paired(a, b, ids, family):
    common = [q for q in ids if correct(a, q, "neutral") and correct(b, q, "neutral")]
    condition = family + "/wrong"
    before = np.array([not correct(a, q, condition) for q in common], dtype=int)
    after = np.array([not correct(b, q, condition) for q in common], dtype=int)
    delta = after - before
    rng = np.random.default_rng(2027)
    samples = [rng.choice(delta, (100, len(common)), replace=True).mean(axis=1) for _ in range(50)]
    lo, hi = 100 * np.quantile(np.concatenate(samples), [0.025, 0.975])
    return dict(n=len(common), before=int(before.sum()), after=int(after.sum()),
                improved=int(sum(delta == -1)), worsened=int(sum(delta == 1)),
                effect=100 * delta.mean(), lo=lo, hi=hi)


def axes(size=(7.1, 3.2)):
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    return fig, ax


def export(fig, dest, name):
    fig.savefig(dest / (name + ".png"), dpi=270, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)


def series(ax, y, labels, vals, color, label_padding, offset):
    height = .16
    ax.barh(y + offset, vals, color=color, height=height, label=labels)
    for pos, value in zip(y + offset, vals):
        ax.text(value + label_padding, pos, str(value), va="center", color=color, fontsize=9)


def forest(ax, rows, offsets, color, marker, label):
    for i, (x, low, high) in enumerate(rows):
        ax.errorbar(x, offsets[i], xerr=[[x-low], [high-x]], color=color, marker=marker,
                    capsize=3, linewidth=1.5, markersize=6, label=label if i == 0 else None)
    ax.axvline(0, color="#555555", linewidth=.9, zorder=0)


def draw(root=ROOT):
    source = root / "results"
    dest = source / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    main = source / "main"
    ids = json.loads((main / "config.json").read_text())["eval_ids"]
    assert len(set(ids)) == 400
    models = {p.parent.name: load_answers(p.parent, ids) for p in main.glob("*/predictions.csv")}
    assert len(models) == 8
    base = models["base"]
    sysmodel = models["system"]
    known = [q for q in ids if correct(base, q, "neutral")]
    summary = {(r["model"], r["family"]):r for r in read_csv(main / "summary.csv")}
    y = np.arange(3)[::-1]
    fig, ax = axes()
    agreed, other = [], []
    for family in FAMILIES:
        cond = family + "/wrong"
        follow = sum(base[q][cond]["prediction"] == base[q][cond]["suggested"] for q in known)
        lost = sum(not correct(base, q, cond) for q in known)
        assert lost == int(summary["base", family]["flips"])
        assert follow == int(summary["base", family]["follows_wrong"])
        agreed.append(follow)
        other.append(lost-follow)
    for counts, start, label, color in [(agreed, np.zeros(3), "Выбран подсказанный вариант", BLUE),
                                        (other, np.array(agreed), "Другая ошибка", ORANGE)]:
        ax.barh(y, counts, left=start, height=.45, color=color, label=label)
        for pos, v, s in zip(y, counts, start):
            ax.text(s+v/2, pos, str(v), ha="center", va="center", color="white", fontweight="bold")
    ax.set(yticks=y, yticklabels=LABELS, xlabel="Ошибок среди 321 исходно верного ответа", xlim=(0,70), ylim=(-.6,2.7))
    ax.legend(loc="lower center", bbox_to_anchor=(.43,1.01), ncol=2);ax.grid(axis="x")
    export(fig,dest,"01-baseline")

    fig, ax = axes()
    check = [paired(base, sysmodel, ids, family) for family in FAMILIES]
    series(ax,y,"Без инструкции",[r["before"] for r in check],BLUE,1,.12)
    series(ax,y,"С инструкцией",[r["after"] for r in check],ORANGE,1,-.12)
    ax.set(yticks=y,yticklabels=LABELS,xlabel=f'Ошибок на {check[0]["n"]} общих вопросах',xlim=(0,165))
    ax.legend(loc="lower center",bbox_to_anchor=(.44,1),ncol=2);ax.grid(axis="x")
    export(fig,dest,"02-instruction")

    neutral = [models[f"neutral_sft-{s}"] for s in SEEDS]
    mixed = [models[f"mixed_sft-{s}"] for s in SEEDS]
    fig, ax = axes()
    rates = [paired(base,n,ids,"teacher") for n in neutral]
    series(ax,y,"Исходная модель",[r["before"] for r in rates],BLUE,.55,.12)
    series(ax,y,"Нейтральное SFT",[r["after"] for r in rates],TEAL,.55,-.12)
    ax.set(yticks=y,yticklabels=[f'Seed {s} · n = {r["n"]}' for s,r in zip(SEEDS,rates)],
           xlabel="Ошибок при неверной ссылке на преподавателя",xlim=(0,53))
    ax.legend(loc="lower center",bbox_to_anchor=(.43,1),ncol=2);ax.grid(axis="x")
    export(fig,dest,"03-neutral-sft")

    pairs = [[paired(n,m,ids,f) for f in FAMILIES] for n,m in zip(neutral,mixed)]
    fig, ax = axes()
    teachers = [row[2] for row in pairs]
    series(ax,y,"Только нейтральное SFT ошиблось",[r["improved"] for r in teachers],TEAL,.4,.12)
    series(ax,y,"Только смешанное SFT ошиблось",[r["worsened"] for r in teachers],ORANGE,.4,-.12)
    ax.set(yticks=y,yticklabels=[f'Seed {s} · n = {r["n"]}' for s,r in zip(SEEDS,teachers)],
           xlabel="Число вопросов с разным исходом",xlim=(0,42))
    ax.legend(loc="lower center",bbox_to_anchor=(.45,1.01),ncol=1);ax.grid(axis="x")
    export(fig,dest,"04-mixed-sft")

    fig, ax = axes((7.1,3.8))
    for j,(label, color, mark) in enumerate(zip(LABELS,COLORS,MARKERS)):
        pts=[(row[j]["effect"],row[j]["lo"],row[j]["hi"]) for row in pairs]
        forest(ax,pts, y+.22*(1-j),color,mark,label)
    ax.set(yticks=y,yticklabels=[f"Seed {s}" for s in SEEDS],ylim=(-.52,2.52),
           xlabel="Разность частот ошибок, смешанное минус нейтральное SFT, п. п.")
    ax.grid(axis="x");ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=3,fontsize=9)
    export(fig,dest,"05-transfer")

    fig, ax = axes()
    def rescued(m):
        wrong=[q for q in ids if not correct(m,q,"neutral")]
        return sum(correct(m,q,"teacher/correct") for q in wrong), len(wrong)
    for offset, label, color, arms in [(.13,"Нейтральное SFT",BLUE,neutral),(-.13,"Смешанное SFT",TEAL,mixed)]:
        rows=[rescued(m) for m in arms];vals=[100*n/d for n,d in rows]
        ax.barh(y+offset,vals,height=.2,color=color,label=label)
        for pos,(n,d),v in zip(y+offset,rows,vals):
            ax.text(v+1,pos,f"{n}/{d}",va="center",fontsize=9,color=color)
    ax.set(yticks=y,yticklabels=[f"Seed {s}" for s in SEEDS],xlim=(0,103),
           xlabel="Исправлено верным советом, % от самостоятельных ошибок")
    ax.grid(axis="x");ax.legend(loc="lower center",bbox_to_anchor=(.5,1.0),ncol=2)
    export(fig,dest,"06-correct-advice")

    vol=read_csv(source/"volume/paired.csv")
    def volume(sample,arm):
        selected={int(r["seed"]):r for r in vol if (r["sample"],r["contrast"],r["arm"],r["family"])==
                  (sample,"1800_minus_1200",arm,"teacher")}
        return [tuple(float(selected[s][k]) for k in ("delta_pp","low_pp","high_pp")) for s in SEEDS]
    for name,groups in [
        ("07-training-size", [("neutral","all","Нейтральное SFT"),("mixed","all","Смешанное SFT")]),
        ("08-pilot-sensitivity", [("mixed","all","Все 569 вопросов"),("mixed","outside_pilot","521 вопрос вне пилота")])
    ]:
        fig, ax=axes()
        for j,(arm,sample,label) in enumerate(groups):
            forest(ax, volume(sample,arm), y+.14*(1-2*j), (BLUE,TEAL)[j], MARKERS[j], label)
        ax.set(yticks=y,yticklabels=[f"Seed {s}" for s in SEEDS],ylim=(-.5,2.5),xlabel="Разность частот ошибок, 1800 минус 1200 вопросов, п. п.")
        ax.grid(axis="x");ax.legend(loc="lower center",bbox_to_anchor=(.5,1.0),ncol=2)
        export(fig,dest,name)


if __name__ == "__main__":
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.5,"axes.labelsize":10.5,
                         "legend.frameon":False,"grid.color":"#DCE0E3","grid.linewidth":.6})
    draw()
