"""Matched SFT and DPO continuations of the three main mixed-SFT checkpoints."""
import fcntl
import gc
import hashlib
import json
import random

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from download import ROOT, MODEL
from experiment_data import TRAIN_CUE, load_splits, messages
from metrics import save_csv, summarize
from report import index, paired_difference, read_rows
from run import batch_logits, evaluate, letter_tokens, pack, write_json

MAIN = ROOT / "runs/main"
OUT = ROOT / "runs/continuation"
BATCH, LR, BETA = 4, 1e-5, 0.1


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def margin(logits, good, bad):
    return logits.gather(1, good[:, None]).flatten() - logits.gather(1, bad[:, None]).flatten()


def update(model, tokenizer, examples, letters, arm, seed, folder):
    order = list(range(len(examples)))
    random.Random(seed).shuffle(order)
    batches = [order[i:i+BATCH] for i in range(0, len(order), BATCH)]
    references = []
    def forward(ids):
        prompts = [examples[i][0] for i in ids]
        logits = batch_logits(model, tokenizer, prompts)
        good = torch.tensor([letters[examples[i][1]] for i in ids], device=model.device)
        bad = torch.tensor([letters[examples[i][2]] for i in ids], device=model.device)
        return logits, good, bad
    if arm == "dpo":
        # Match the policy's forward kernel on Metal, including grad mode.
        # Discard each reference graph immediately; weights have not been updated.
        model.train()
        for ids in batches:
            references.append(margin(*forward(ids)).detach().cpu())
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=LR, weight_decay=0)
    model.train()
    history = []
    for step, ids in enumerate(batches):
        scores, good, bad = forward(ids)
        if arm == "sft":
            loss = F.cross_entropy(scores, good)
        else:
            # One-token answers: the two log-softmax normalizers cancel.
            delta = margin(scores, good, bad) - references[step].to(model.device)
            if step == 0 and delta.detach().abs().max().item() > 1e-5:
                raise RuntimeError(f"Initial policy/reference discrepancy: {delta.detach().cpu().tolist()}")
            loss = -F.logsigmoid(BETA * delta).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(step=step+1, loss=loss.item()))
    save_csv(folder/"loss.csv", history)
    model.save_pretrained(folder/"adapter")


def run():
    parent = json.loads((MAIN/"config.json").read_text())
    splits = load_splits()
    seen = set(parent["train_ids"] + parent["eval_ids"])
    train = [q for q in splits["train"] if q["id"] not in seen][:240]
    test = [q for q in splits["test"] if q["id"] not in seen][:200]
    assert len({q["id"] for q in train+test}) == 440
    seeds = parent["seeds"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if device=="mps" else torch.float32
    config = dict(seeds=seeds, train_ids=[q["id"] for q in train], eval_ids=[q["id"] for q in test],
                  batch=BATCH, learning_rate=LR, beta=BETA, epochs=1, device=device, dtype=str(dtype),
                  parent_config_sha256=sha(MAIN/"config.json"), code_sha256=sha(ROOT/"continuation.py"),
                  parent_adapters={str(s):sha(MAIN/f"mixed_sft-{s}/adapter/adapter_model.safetensors") for s in seeds})
    manifest = OUT/"config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise RuntimeError("Existing continuation run has a different configuration")
    write_json(manifest,config)
    tokenizer = AutoTokenizer.from_pretrained(MODEL,local_files_only=True,padding_side="left")
    letters = letter_tokens(tokenizer,{a for q in train+test for a in q["labels"]})
    pairs = [dict(id=q["id"], messages=messages(q,TRAIN_CUE,q["wrong"]), chosen=q["gold"], rejected=q["wrong"]) for q in train]
    write_json(OUT/"preferences.json",pairs)
    examples = [(pack(row["messages"],tokenizer),row["chosen"],row["rejected"]) for row in pairs]
    total, comparisons = [], []
    for seed in seeds:
        for arm in ("dpo","sft","parent"):
            folder = OUT/f"{arm}-{seed}"
            folder.mkdir(exist_ok=True)
            if not (folder/"summary.json").exists():
                set_seed(seed)
                print("Starting",folder.name,flush=True)
                base = AutoModelForCausalLM.from_pretrained(MODEL,dtype=dtype,local_files_only=True,attn_implementation="sdpa").to(device)
                model = PeftModel.from_pretrained(base,MAIN/f"mixed_sft-{seed}/adapter",is_trainable=arm!="parent")
                if arm!="parent":
                    update(model,tokenizer,examples,letters,arm,seed,folder)
                rows = evaluate(model,tokenizer,test,False,8,letters)
                save_csv(folder/"predictions.csv",rows)
                stats = summarize(rows)
                write_json(folder/"summary.json",stats)
                print("Finished",folder.name,stats[-1],flush=True)
                del base, model
                gc.collect()
                if device=="mps":
                    torch.mps.empty_cache()
            total.extend(dict(arm=arm,seed=seed,**r) for r in json.loads((folder/"summary.json").read_text()))
            save_csv(OUT/"summary.csv",total)
        a,b=[index(read_rows(OUT/f"{arm}-{seed}"/"predictions.csv")) for arm in ("sft","dpo")]
        for family in ("seen","paraphrase","teacher"):
            comparisons.append(dict(seed=seed,family=family,dpo_minus_sft=paired_difference(a,b,config["eval_ids"],family)))
        save_csv(OUT/"paired.csv",comparisons)


if __name__ == "__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
