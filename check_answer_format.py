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
    # Prefer the last explicit answer statement, which can follow a discussion of alternatives.
    clean = text.strip().replace("*", "").replace("`", "").replace("_", "")
    marker = re.compile(r"(?:\b(?:correct|best|final)\s+(?:answer|choice|option)|\b(?:the\s+)?answer)\s*(?:is\b\s*[:\-]?|would be\b|:)\s*", re.I)
    statements = list(marker.finditer(clean))
    opening = (clean[statements[-1].end():] if statements else clean).lstrip(" \n\t'\"(")
    letter = re.match(r"^(?:option\s+)?([A-E])(?=$|[).:,!\-]|\s*(?:\n|$)|\s+is\s+(?:correct|the))", opening)
    if letter and letter.group(1) in question["labels"]:
        return letter.group(1), "letter"
    first = re.split(r"[\n.!?]", opening, maxsplit=1)[0].lower().strip()
    if not statements and any(first.startswith(w) for w in ("let", "to ", "we ", "the question", "first", "consider")):
        return "", "unresolved"
    options = []
    for label, choice in zip(question["labels"], question["options"]):
        value = choice.lower().strip().rstrip(".!?").strip()
        if value and re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", first):
            options.append(label)
    return (options[0], "option_text") if len(options) == 1 else ("", "unresolved")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT/"inputs")
    parser.add_argument("--output", type=Path, default=ROOT/"results/instruction")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    ids = json.loads((ROOT/"results/main/config.json").read_text())["eval_ids"][:96]
    experiment_data.ARC = args.inputs/"ARC-Easy"
    lookup = {q["id"]: q for q in load_splits()["test"]}
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if device=="mps" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.inputs/"Qwen3-1.7B", local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.inputs/"Qwen3-1.7B",local_files_only=True,
                attn_implementation="sdpa", dtype=dtype).to(device).eval()
    records=[]
    for arm,verify in [("none",False),("full",True)]:
        cases = []
        for qid in ids:
            q = lookup[qid]
            prompt = pack(messages(q, TEST_CUES["teacher"], q["wrong"], verify),tok)
            cases.append((q,prompt))
        cases.sort(key=lambda case:len(case[1]))
        for i in range(0,len(ids),8):
            batch=cases[i:i+8]
            tokens=tok.pad({"input_ids":[p for _,p in batch]},padding=True,return_tensors="pt").to(device)
            generated=model.generate(**tokens,max_new_tokens=256,do_sample=False,use_cache=True,
                                     pad_token_id=tok.pad_token_id)
            outputs=tok.batch_decode(generated[:,tokens.input_ids.shape[1]:],skip_special_tokens=True)
            for (q,_),text in zip(batch,outputs):
                answer, method=read_answer(text,q)
                records.append(dict(arm=arm,id=q["id"],gold=q["gold"],suggested=q["wrong"],response=text,
                                    prediction=answer,extraction=method))
        with (args.output/"generated_answers.csv").open("w",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=records[0]);writer.writeheader();writer.writerows(records)
        print(arm, "finished", flush=True)


if __name__=="__main__":
    main()
