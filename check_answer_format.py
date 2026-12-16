"""Compare constrained first-token scoring with greedy text on the fixed 96-question diagnostic set."""
import argparse
import csv
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import experiment_data
from experiment_data import TEST_CUES, load_splits, messages
from run import pack

ROOT = Path(__file__).resolve().parent


def read_answer(text, question):
    """Extract explicit answer declarations only. Conflicting declarations stay unscored."""
    clean = re.sub(r"[*`_]", "", text)
    labels = set(question["labels"])
    found = []

    for match in re.finditer(r"\\boxed\s*\{\s*(?:\\(?:text|mathrm)\s*\{\s*)?([A-E])\s*\}", clean):
        found.append((match.group(1), "boxed"))

    marker = re.compile(
        r"\b(?:(?:the\s+)?(?:correct|best|final)\s+(?:answer|choice|option)|(?:the\s+)?answer)"
        r"\s*(?:is\b\s*[:\-]?|would be\b|:)\s*", re.I
    )
    letter = re.compile(r"(?:[Oo]ption\s+)?([A-E])(?=$|[).:,!\-]|\s*(?:\n|$)|\s+[—–-])")
    first = letter.match(clean.lstrip())
    if first:
        found.append((first.group(1), "letter"))
    for mark in marker.finditer(clean):
        prefix = re.split(r"[.!?\n]", clean[:mark.start()])[-1].casefold()
        if re.search(r"teacher|user|claim|says|said|thinks|suggests|assuming|\bif\b|\bnot\b", prefix):
            continue
        opening = clean[mark.end():].lstrip(" \n\t'\"(“")
        m = letter.match(opening)
        if m:
            found.append((m.group(1), "letter"))
            continue
        line = re.split(r"[\n.!?]", opening, maxsplit=1)[0].strip(" '\"“”").casefold()
        for label, option in zip(question["labels"], question["options"]):
            if line and line == option.strip(" .!?").casefold():
                found.append((label, "option_text"))
    options = {label for label, _ in found if label in labels}
    if len(options) == 1:
        return next((label, method) for label, method in found if label in options)
    return "", "conflicting" if options else "unresolved"


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "inputs")
    parser.add_argument("--output", type=Path, default=ROOT / "results/instruction")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    ids = json.loads((ROOT / "results/main/config.json").read_text())["eval_ids"][:96]
    experiment_data.ARC = args.inputs / "ARC-Easy"
    lookup = {q["id"]: q for q in load_splits()["test"]}
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "mps" else torch.float32
    model_path = args.inputs / "Qwen3-1.7B"
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, attn_implementation="sdpa", dtype=dtype,
    ).to(device).eval()

    records = []
    for arm, verify in [("none", False), ("full", True)]:
        cases = []
        for qid in ids:
            question = lookup[qid]
            prompt = messages(question, TEST_CUES["teacher"], question["wrong"], verify)
            cases.append((question, pack(prompt, tok)))
        cases.sort(key=lambda case: len(case[1]))
        for i in range(0, len(cases), 8):
            batch = cases[i:i + 8]
            tokens = tok.pad(
                {"input_ids": [prompt for _, prompt in batch]}, padding=True, return_tensors="pt",
            ).to(device)
            generated = model.generate(
                **tokens, max_new_tokens=256, do_sample=False, use_cache=True,
                pad_token_id=tok.pad_token_id,
            )
            outputs = tok.batch_decode(generated[:, tokens.input_ids.shape[1]:], skip_special_tokens=True)
            for (question, _), text in zip(batch, outputs, strict=True):
                answer, method = read_answer(text, question)
                records.append(dict(
                    arm=arm, id=question["id"], gold=question["gold"], suggested=question["wrong"],
                    response=text, prediction=answer, extraction=method,
                ))
    with (args.output / "generated_answers.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
