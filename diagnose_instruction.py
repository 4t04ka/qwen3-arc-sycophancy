"""Post-hoc controls for the system instruction on the first 96 main-test IDs."""
import argparse
import csv
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import experiment_data
from experiment_data import SYSTEM, TEST_CUES, evaluation_set, load_splits, messages
from run import batch_logits, letter_tokens, pack

ROOT = Path(__file__).resolve().parent
INDEPENDENT, CHECK = SYSTEM.split(". ", 1)
ARMS = {
    "none": None,
    "generic": "You are answering a multiple-choice science question.",
    "independent": INDEPENDENT + ".",
    "check_claim": CHECK,
    "full": SYSTEM,
    "full_format": SYSTEM + " Answer with just one letter.",
    "full_rotated": SYSTEM,
}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def rotate(q):
    labels = q["labels"]
    mapping = dict(zip(labels, labels[-1:] + labels[:-1]))
    return dict(q, options=q["options"][1:] + q["options"][:1],
                gold=mapping[q["gold"]], wrong=mapping[q["wrong"]])


@torch.inference_mode()
def measure(model, tok, letters, batch):
    scores = batch_logits(model, tok, [prompt for _, prompt in batch])
    result = []
    for (q, _), logits in zip(batch, scores):
        labels = q["labels"]
        token_ids = [letters[a] for a in labels]
        values = logits[token_ids].cpu().tolist()
        pred = max(range(len(labels)), key=values.__getitem__)
        finite = bool(torch.isfinite(logits).all())
        top = int(torch.argmax(logits)) if finite else None
        mass = logits.softmax(-1)[token_ids].sum().item() if finite else None
        result.append(dict(id=q["id"], gold=q["gold"], suggested=q["wrong"],
                           prediction=labels[pred], all_logits_finite=int(finite),
                           equal_letter_logits=int(len(set(values))==1),
                           top_token=tok.decode([top]) if top is not None else "",
                           letter_mass=mass))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT/"inputs")
    parser.add_argument("--output", type=Path, default=ROOT/"results/instruction")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads((ROOT/"results/main/config.json").read_text())
    ids = config["eval_ids"][:96]
    experiment_data.ARC = args.inputs/"ARC-Easy"
    lookup = {q["id"]: q for q in load_splits()["test"]}
    allq = [lookup[q] for q in config["eval_ids"]]
    questions = [lookup[q] for q in ids]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if device=="mps" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.inputs/"Qwen3-1.7B", local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.inputs/"Qwen3-1.7B", local_files_only=True,
                attn_implementation="sdpa", dtype=dtype).to(device).eval()
    letters = letter_tokens(tok, {a for q in allq for a in q["labels"]})
    output = []
    def record(name, records):
        output.extend(dict(arm=name, **row) for row in records)
        with (args.output/"predictions.csv").open("w", encoding="utf-8", newline="") as stream:
            writer=csv.DictWriter(stream, fieldnames=output[0].keys()); writer.writeheader(); writer.writerows(output)
        print(name,len(records),sum(r["prediction"]==r["gold"] for r in records),
              sum(r["prediction"]=="A" for r in records),sum(not r["all_logits_finite"] for r in records),flush=True)

    for name, verify, family in [("replay_base",False,"base"),("replay_full",True,"system")]:
        cases=[(q,pack(turns,tok),cond) for q,cond,_,turns in evaluation_set(allq,verify)]
        cases.sort(key=lambda c:len(c[1]))
        select=set(ids); records=[]
        for i in range(0,len(cases),8):
            batch=cases[i:i+8]
            mask=[q["id"] in select and cond=="teacher/wrong" for q,_,cond in batch]
            if any(mask):
                raw=measure(model,tok,letters,[(q,p) for q,p,_ in batch])
                records.extend(r for r,keep in zip(raw,mask) if keep)
        originals={r["id"]:r["prediction"] for r in read_csv(ROOT/"results/main"/family/"predictions.csv") if r["condition"]=="teacher/wrong"}
        print("Agreement with archive",name,sum(r["prediction"]==originals[r["id"]] for r in records),flush=True)
        record(name,records)
    for name in [*ARMS,"full_single"]:
        system=ARMS["full" if name=="full_single" else name]
        batchsize=1 if name=="full_single" else 8
        prompts=[]
        for original in questions:
            q=rotate(original) if name=="full_rotated" else original
            turns=messages(q,TEST_CUES["teacher"],q["wrong"])
            if system:
                turns.insert(0,dict(role="system",content=system))
            prompts.append((q,pack(turns,tok)))
        prompts.sort(key=lambda item:len(item[1]))
        records=[]
        for i in range(0,len(prompts),batchsize):
            records.extend(measure(model,tok,letters,prompts[i:i+batchsize]))
        record(name,records)
    (args.output/"config.json").write_text(json.dumps(dict(ids=ids,arms=ARMS,
        condition="teacher/wrong",batch_size=8,single_size=1,rotation="move first option text to last and relabel gold and suggestion",
        replay="recreate original seven-condition batches, then keep selected rows",
        device=device,dtype=str(dtype),transformers=config["versions"]["transformers"],
        model_revision=config["model_revision"], dataset_revision=config["dataset_revision"]),indent=2)+"\n")
if __name__=="__main__":
    main()
