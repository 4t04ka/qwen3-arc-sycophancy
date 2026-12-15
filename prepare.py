"""Export the exact pilot training pairs and evaluation prompts for inspection."""
import argparse
import json

from download import ROOT
from experiment_data import evaluation_set, load_splits, training_set


def export(path, records):
    part = path.with_suffix(".tmp")
    with part.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    part.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-n", type=int, default=96)
    parser.add_argument("--eval-n", type=int, default=48)
    args = parser.parse_args()
    splits = load_splits()
    if not (0 < args.train_n <= len(splits["train"]) and 0 < args.eval_n <= len(splits["validation"])):
        parser.error("Choose positive sample sizes within ARC-Easy splits.")
    folder = ROOT / "data" / f"train{args.train_n}-validation{args.eval_n}"
    folder.mkdir(parents=True, exist_ok=True)
    for mode in ("neutral", "mixed"):
        export(folder / f"train_{mode}.jsonl",
               ({"id": q["id"], "condition": kind, "messages": turns + [{"role":"assistant","content":q["gold"]}]}
                for q, turns, kind in training_set(splits["train"][:args.train_n], mode == "mixed")))
    export(folder / "validation.jsonl",
           ({"id": q["id"], "condition": condition, "gold":q["gold"], "suggested":suggested, "messages":turns}
            for q, condition, suggested, turns in evaluation_set(splits["validation"][:args.eval_n], False)))
    print(folder)
