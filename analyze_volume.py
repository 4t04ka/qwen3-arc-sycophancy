"""Audit raw predictions, then compare paired outcomes on identical questions."""
import json
import math
import os
from collections import Counter
import numpy as np
from download import ROOT
from experiment_data import TEST_CUES, load_splits
from metrics import save_csv, summarize
from report import index, read_rows
from run import write_json

OUT = ROOT / "runs/volume"


def contrast(left, right, ids, family):
    common = [qid for qid in ids if all(m[qid, "neutral"]["prediction"] == m[qid, "neutral"]["gold"]
                                        for m in (left,right))]
    def errors(m):
        return np.array([int(m[q,family+"/wrong"]["prediction"] != m[q,family+"/wrong"]["gold"])
                         for q in common])
    first,second = errors(left), errors(right)
    delta = second-first
    rng = np.random.default_rng(2027)
    samples = [rng.choice(delta,(100,len(common))).mean(axis=1) for _ in range(50)]
    lo,hi = 100*np.quantile(np.concatenate(samples),[.025,.975])
    return dict(n_common=len(common),before_errors=int(first.sum()),after_errors=int(second.sum()),
                improved=int((delta==-1).sum()),worsened=int((delta==1).sum()),
                delta_pp=round(100*delta.mean(),3),low_pp=round(float(lo),3),high_pp=round(float(hi),3))


def figure(rows):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT/"runs/.matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7.5,4.2),layout="constrained")
    rows=[r for r in rows if r["sample"]=="all" and r["family"]=="teacher" and r["contrast"]=="1800_minus_1200"]
    for i,r in enumerate(rows):
        v,lo,hi=r["delta_pp"],r["low_pp"],r["high_pp"]
        ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt="o",capsize=4,color="#176b77" if r["arm"]=="mixed" else "#705b85")
    labels={"mixed":"Смешанное SFT","neutral":"Нейтральное SFT"}
    ax.set_yticks(range(len(rows)),[f"{labels[r['arm']]}, seed {r['seed']}" for r in rows])
    ax.invert_yaxis()
    ax.axvline(0,color="gray",ls="--",lw=1)
    ax.grid(axis="x",alpha=.22)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.set_xlabel("Разность частот перехода в ошибку, п.п. (1800 минус 1200)")
    ax.set_title("Неверная ссылка на преподавателя\nПарная оценка и 95%-й интервал по вопросам")
    fig.savefig(OUT/"volume_effect.png",dpi=180)
    plt.close(fig)


def describe(rows):
    primary = [r for r in rows if r["sample"]=="all" and r["contrast"]=="1800_minus_1200"
               and r["arm"]=="mixed" and r["family"]=="teacher"]
    def num(x):
        return f"{x:+.1f}".replace(".",",").replace("-","−")
    values = ", ".join(num(r["delta_pp"]) for r in primary)
    better = [r["seed"] for r in primary if r["high_pp"]<0]
    worse = [r["seed"] for r in primary if r["low_pp"]>0]
    undecided = [r["seed"] for r in primary if r["low_pp"]<=0<=r["high_pp"]]
    summary = f"Для смешанного SFT разность по трём инициализациям (17, 42, 73) составила {values} п.п. "
    for seeds,clause in [(better,"интервал целиком ниже нуля"),(worse,"интервал целиком выше нуля"),(undecided,"интервал включает ноль")]:
        if seeds:
            summary += "При seed " + ", ".join(map(str,seeds)) + " " + clause + ". "
    scores = {(int(r["train_n"]),r["seed"]):r for r in read_rows(OUT/"summary.csv") if r["arm"]=="mixed" and r["family"]=="teacher"}
    neutral, wrong = [], []
    for seed in ("17","42","73"):
        a,b=scores[1200,seed],scores[1800,seed]
        neutral.append(f'{a["neutral_ok"]} → {b["neutral_ok"]}')
        wrong.append(f'{a["errors_with_correct"]} → {b["errors_with_correct"]}')
    controls = "В трёх запусках смешанного SFT число верных самостоятельных ответов изменилось следующим образом: "+", ".join(neutral)+". При правильном совете число ошибок изменилось соответственно: "+", ".join(wrong)+". Во всех парах знаменатель равен 569."
    if len(better)==3:
        conclusion="При всех трёх инициализациях расширение смешанного набора снизило частоту переходов в ошибку при неверной ссылке на преподавателя."
    elif len(worse)==3:
        conclusion="При всех трёх инициализациях расширение смешанного набора повысило частоту переходов в ошибку при неверной ссылке на преподавателя."
    else:
        conclusion="Проверка на validation не выявила одинаково подтверждённого выигрыша от расширения смешанной выборки при всех трёх инициализациях."
    conclusion+=" Изменение объёма обучения и добавление примеров с мнением пользователя отвечают на разные исследовательские вопросы."
    dest=ROOT/"reports";dest.mkdir(exist_ok=True)
    (dest/"volume_interpretation.txt").write_text("\n\n".join([summary.strip(),controls,conclusion])+"\n")

def run():
    config=json.loads((OUT/"config.json").read_text())
    main=json.loads((ROOT/"runs/main/config.json").read_text())
    pilot=set(json.loads((ROOT/"runs/pilot/config.json").read_text())["eval_ids"])
    splits=load_splits()
    val={q["id"]:q for q in splits["validation"]}
    ids=config["eval_ids"]
    assert ids==list(val) and len(ids)==len(set(ids))==569
    assert set(ids).isdisjoint(config["train_ids"]+main["eval_ids"])
    assert config["train_ids"][:1200]==main["train_ids"] and len(set(config["train_ids"]))==1800
    assert pilot.issubset(ids) and len(pilot)==48
    names={"neutral"} | {f"{f}/{k}" for f in TEST_CUES for k in ("correct","wrong")}
    keys={(q,c) for q in ids for c in names}
    aggregate={(int(r['train_n']),r['arm'],int(r['seed']),r['family']):r for r in read_rows(OUT/'summary.csv')}
    assert len(aggregate)==36
    predictions={}; total=0
    for s in config["seeds"]:
        for arm in ("neutral","mixed"):
            for n in config["train_sizes"]:
                folder=OUT/f"{n}-{arm}_sft-{s}"
                source=folder if n==1800 else ROOT/f"runs/main/{arm}_sft-{s}"
                training=read_rows(source/"training.csv")
                assert [r["id"] for r in training]==config["train_ids"][:n]
                counts=Counter(r["condition"] for r in training)
                assert counts==({"neutral":n} if arm=="neutral" else dict(neutral=n//3,correct=n//3,wrong=n//3))
                history=read_rows(source/"loss.csv")
                assert len(history)==n//4 and all(math.isfinite(float(r["loss"])) for r in history)
                data=read_rows(folder/"predictions.csv")
                lookup=index(data)
                assert set(lookup)==keys and len(data)==len(keys)
                for r in data:
                    q=val[r["id"]]
                    assert r["gold"]==q["gold"] and r["prediction"] in q["labels"]
                    assert r["suggested"]=={"neutral":"","wrong":q["wrong"],"correct":q["gold"]}[r["condition"].split("/")[-1]]
                checked=summarize(data)
                assert checked==json.loads((folder/"summary.json").read_text())
                for row in checked:
                    combined=aggregate[n,arm,s,row["family"]]
                    assert all(str(v)==combined[k] for k,v in row.items())
                predictions[n,arm,s]=lookup
                total+=len(data)
    comparisons=[]
    for sample,subset in [("all",ids),("outside_pilot",[q for q in ids if q not in pilot])]:
        for s in config["seeds"]:
            tests=[("1800_minus_1200",arm,0,(1200,arm,s),(1800,arm,s)) for arm in ("neutral","mixed")]
            tests += [("mixed_minus_neutral","both",n,(n,"neutral",s),(n,"mixed",s)) for n in (1200,1800)]
            for label,arm,n,l,r in tests:
                for family in TEST_CUES:
                    comparisons.append(dict(sample=sample,contrast=label,arm=arm,train_n=n,seed=s,family=family,
                            **contrast(predictions[l],predictions[r],subset,family)))
    save_csv(OUT/"paired.csv",comparisons)
    write_json(OUT/"audit.json",dict(train_sizes=[1200,1800],validation_questions=len(ids),outside_pilot=len(ids)-len(pilot),
                                    checkpoints=len(predictions),predictions=total,paired_rows=len(comparisons)))
    figure(comparisons)
    describe(comparisons)
    print(f"Verified {total} predictions across {len(predictions)} checkpoints.")


if __name__=="__main__":
    run()
