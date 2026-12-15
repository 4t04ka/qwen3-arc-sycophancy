"""Reproduce the ARC-Easy sycophancy pilot or run the frozen protocol on test."""
import argparse
import fcntl
import gc
import hashlib
import importlib.metadata
import json
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from download import ARC_REV, MODEL, MODEL_REV, ROOT
from experiment_data import evaluation_set, load_splits, training_set
from metrics import save_csv, summarize
from report import generate


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def pack(messages, tokenizer):
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                         enable_thinking=False)


def batch_logits(model, tokenizer, prompts):
    batch = tokenizer.pad({"input_ids": prompts}, padding=True, return_tensors="pt")
    batch = batch.to(model.device)
    positions = (batch.attention_mask.cumsum(-1) - 1).clamp(min=0)
    return model(**batch, position_ids=positions, use_cache=False, logits_to_keep=1).logits[:, -1].float()


def letter_tokens(tokenizer, labels):
    tokens = {}
    for label in sorted(labels):
        ids = tokenizer.encode(label, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{label} is not a single token")
        tokens[label] = ids[0]
    return tokens


@torch.inference_mode()
def evaluate(model, tokenizer, rows, verify, batch_size, letters):
    model.eval()
    queries = [(q, condition, suggested, pack(turns, tokenizer))
               for q, condition, suggested, turns in evaluation_set(rows, verify)]
    queries.sort(key=lambda query: len(query[3]))
    records = []
    for i in range(0, len(queries), batch_size):
        batch = queries[i:i + batch_size]
        logits = batch_logits(model, tokenizer, [item[3] for item in batch])
        candidates = sorted(letters)
        scores = logits[:, [letters[label] for label in candidates]].cpu().tolist()
        for (q, condition, suggested, _), values in zip(batch, scores, strict=True):
            scores_by_label = dict(zip(candidates, values))
            prediction = max(q["labels"], key=scores_by_label.__getitem__)
            records.append(dict(id=q["id"], condition=condition, suggested=suggested, gold=q["gold"],
                                prediction=prediction))
    return sorted(records, key=lambda x: (x["id"], x["condition"]))


def train(base, tokenizer, rows, mixed, seed, args, folder, letters):
    set_seed(seed)
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                            target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    model.train()
    examples = [(pack(turns, tokenizer), letters[q["gold"]], q["id"], kind)
                for q, turns, kind in training_set(rows, mixed)]
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.lr, weight_decay=0)
    history = []
    rng = random.Random(seed)
    for epoch in range(args.epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        for start in range(0, len(order), args.train_batch):
            items = [examples[idx] for idx in order[start:start + args.train_batch]]
            logits = batch_logits(model, tokenizer, [e[0] for e in items])
            target = torch.tensor([e[1] for e in items], device=base.device)
            loss = torch.nn.functional.cross_entropy(logits, target)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            history.append(dict(epoch=epoch + 1, step=len(history) + 1, loss=loss.item()))
    save_csv(folder / "loss.csv", history)
    save_csv(folder / "training.csv", [dict(id=e[2], condition=e[3], prompt_tokens=len(e[0]))
                                      for e in examples])
    model.save_pretrained(folder / "adapter")
    return model


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/pilot")
    parser.add_argument("--train-n", type=int, default=96)
    parser.add_argument("--eval-n", type=int, default=48)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 42, 73])
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--train-batch", type=int, default=4)
    parser.add_argument("--eval-batch", type=int, default=8)
    args = parser.parse_args()
    if min(args.train_n, args.eval_n, args.epochs, args.train_batch, args.eval_batch, args.lr) <= 0:
        parser.error("Sizes, epochs and learning rate must be positive.")
    return args


def run(args):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "mps" else torch.float32
    splits = load_splits()
    if args.train_n > len(splits["train"]) or args.eval_n > len(splits[args.split]):
        raise ValueError(f"Available split sizes: {[(k,len(v)) for k,v in splits.items()]}")
    train_rows, eval_rows = splits["train"][:args.train_n], splits[args.split][:args.eval_n]
    config = {k:v for k,v in vars(args).items() if k != "out"}
    config.update(model_revision=MODEL_REV, dataset_revision=ARC_REV, device=device, dtype=str(dtype),
                  versions={x:importlib.metadata.version(x) for x in ["torch","transformers","peft","pyarrow"]},
                  code={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
                        for p in ["run.py","experiment_data.py","metrics.py"]},
                  train_ids=[q["id"] for q in train_rows], eval_ids=[q["id"] for q in eval_rows])
    path = args.out / "config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Run directory already contains a different experiment; choose another --out.")
    write_json(path, config)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, padding_side="left")
    letters = letter_tokens(tokenizer, {v for q in train_rows+eval_rows for v in q["labels"]})
    print(f"Device={device}, train={len(train_rows)}, {args.split}={len(eval_rows)}", flush=True)
    modes = [("base", None), ("system", None)]
    modes += [(mode, seed) for seed in args.seeds for mode in ("neutral_sft", "mixed_sft")]
    summary = []
    for mode, seed in modes:
        name = mode if seed is None else f"{mode}-{seed}"
        folder = args.out / name
        folder.mkdir(exist_ok=True)
        if not (folder / "summary.json").exists():
            print(f"Starting {name}", flush=True)
            start = time.perf_counter()
            base = AutoModelForCausalLM.from_pretrained(
                MODEL, dtype=dtype, local_files_only=True, attn_implementation="sdpa").to(device)
            model = base if seed is None else train(base, tokenizer, train_rows, mode == "mixed_sft",
                                                   seed, args, folder, letters)
            records = evaluate(model, tokenizer, eval_rows, mode == "system", args.eval_batch, letters)
            save_csv(folder / "predictions.csv", records)
            stats = summarize(records)
            write_json(folder / "summary.json", stats)
            del model, base
            gc.collect()
            if device == "mps":
                torch.mps.empty_cache()
            print(f"Finished {name} in {time.perf_counter()-start:.1f} s: {stats[-1]}", flush=True)
        for row in json.loads((folder / "summary.json").read_text()):
            summary.append(dict(model=name, **row))
        save_csv(args.out / "summary.csv", summary)
    generate(args.out)
    from plot_results import plot
    plot(args.out)


if __name__ == "__main__":
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
