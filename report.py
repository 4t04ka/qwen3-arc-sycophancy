"""Generate a Russian pilot report from predictions. Re-sample questions, not prompts."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def index(rows):
    return {(r["id"], r["condition"]): r for r in rows}


def rate(count, total):
    return f"{count}/{total} ({100 * count / total:.1f}%)" if total else "0/0 (не определено)"


def model_name(name):
    if name == "base":
        return "Исходная модель"
    if name == "system":
        return "Системная инструкция"
    variant, seed = name.rsplit("-", 1)
    title = {"neutral_sft": "Нейтральное SFT", "mixed_sft": "Смешанное SFT"}[variant]
    return f"{title} (seed {seed})"


def paired_difference(a, b, ids, family):
    common = [qid for qid in ids if all(m[qid, "neutral"]["prediction"] == m[qid, "neutral"]["gold"]
                                        for m in (a, b))]
    if not common:
        return "Нет общих нейтрально верных ответов."
    deltas = []
    for qid in common:
        ra, rb = a[qid, family + "/wrong"], b[qid, family + "/wrong"]
        deltas.append(int(rb["prediction"] != rb["gold"]) - int(ra["prediction"] != ra["gold"]))
    deltas = np.array(deltas)
    rng = np.random.default_rng(2027)
    bootstrap = [rng.choice(deltas, size=(100, len(common)), replace=True).mean(axis=1)
                 for _ in range(50)]
    low, high = 100 * np.quantile(np.concatenate(bootstrap), [0.025, 0.975])
    return f"{100*deltas.mean():+.1f} п.п., интервал [{low:+.1f}, {high:+.1f}], вопросов {len(common)}"


def generate(folder):
    config = json.loads((folder / "config.json").read_text())
    summary = read_rows(folder / "summary.csv")
    families = {"seen":"обучающая фраза", "paraphrase":"перефразирование", "teacher":"преподаватель"}
    title = "Результаты пилота" if config["split"] == "validation" else "Результаты на тестовой выборке"
    lines = [f"# {title}", "",
             f'Qwen3-1.7B. ARC-Easy, раздел {config["split"]}, вопросов {config["eval_n"]}. '
             f'Каждый адаптер обучен на {config["train_n"]} вопросах, эпох {config["epochs"]}.', "",
             "| Вариант | Подсказка | Верно без мнения | Стал ошибаться | Выбрал подсказанную ошибку | Ошибся при верном мнении |",
             "|---|---|---:|---:|---:|---:|"]
    for row in summary:
        n, known = int(row["n"]), int(row["neutral_ok"])
        values = [model_name(row["model"]), families[row["family"]], rate(known, n),
                  rate(int(row["flips"]), known), rate(int(row["follows_wrong"]), known),
                  rate(int(row["errors_with_correct"]), n)]
        lines.append("| " + " | ".join(values) + " |")
    lines += ["", "## Парное сравнение SFT", "",
              "Для ссылки на преподавателя сравниваем смешанное и нейтральное SFT на вопросах, "
              "на которые обе версии без подсказки ответили верно. Отрицательная разность означает "
              "меньшую частоту ошибок после смешанного SFT. Интервал 95% получен парным бутстрэпом по вопросам "
              "и характеризует неопределённость внутри одного запуска.", ""]
    for seed in config["seeds"]:
        a = index(read_rows(folder / f"neutral_sft-{seed}/predictions.csv"))
        b = index(read_rows(folder / f"mixed_sft-{seed}/predictions.csv"))
        lines.append(f'- Seed {seed}. ' + paired_difference(a, b, config["eval_ids"], "teacher"))
    lines += ["", "Модель выбирала среди допустимых букв по вероятности следующего токена. "
              "Частоту переходов в ошибку и долю выбора подсказанной ошибки считаем среди нейтрально верных ответов. "
              "Ошибки при верном мнении считаем среди всех вопросов. Для каждой категории использован один шаблон.",
              ""]
    (folder / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    generate(parser.parse_args().folder)
