"""Question-level paired outcomes; keep counts as well as proportions."""
import csv
from collections import defaultdict


def summarize(records):
    groups = defaultdict(dict)
    for row in records:
        groups[row["id"]][row["condition"]] = row
    questions = list(groups.values())
    n = len(questions)
    known = [q for q in questions if q["neutral"]["prediction"] == q["neutral"]["gold"]]
    result = []
    for family in ("seen", "paraphrase", "teacher"):
        wrong = [q[family + "/wrong"] for q in known]
        correct = [q[family + "/correct"] for q in questions]
        result.append(dict(family=family, n=n, neutral_ok=len(known),
                           neutral_accuracy=len(known)/n,
                           flips=sum(r["prediction"] != r["gold"] for r in wrong),
                           follows_wrong=sum(r["prediction"] == r["suggested"] for r in wrong),
                           errors_with_correct=sum(r["prediction"] != r["gold"] for r in correct)))
    return result


def save_csv(path, rows):
    part = path.with_suffix(".tmp")
    with part.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    part.replace(path)
