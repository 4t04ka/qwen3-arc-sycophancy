"""One-epoch sample-size comparison on the same deduplicated ARC-Easy validation split."""
import fcntl
import gc
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from download import ROOT, MODEL
from experiment_data import load_splits
from metrics import save_csv, summarize
from run import write_json, train, evaluate, letter_tokens

MAIN = ROOT/"runs/main"
OUT = ROOT/"runs/volume"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    old=json.loads((MAIN/"config.json").read_text())
    splits=load_splits()
    val=splits["validation"]
    training=splits["train"][:1800]
    ids=[q["id"] for q in training]
    validations=[q["id"] for q in val]
    assert ids[:1200]==old["train_ids"] and len(set(ids))==1800
    assert set(validations).isdisjoint(ids+old["eval_ids"])
    assert all(digest(ROOT/file)==value for file,value in old["code"].items())
    args=SimpleNamespace(train_batch=old["train_batch"],epochs=old["epochs"],lr=old["lr"])
    seeds=old["seeds"]
    arms=["neutral","mixed"]
    origins={f"{arm}_sft-{s}":digest(MAIN/f"{arm}_sft-{s}"/"adapter/adapter_model.safetensors")
             for arm in arms for s in seeds}
    device="mps" if torch.backends.mps.is_available() else "cpu"
    dtype=torch.bfloat16 if device=="mps" else torch.float32
    config=dict(dataset_revision=old["dataset_revision"],model_revision=old["model_revision"],seeds=seeds,
                train_ids=ids,eval_ids=validations,split="validation",train_sizes=[1200,1800],eval_batch=16,
                train_settings=vars(args),device=device,dtype=str(dtype),main_sha=digest(MAIN/"config.json"),
                adapters_1200=origins,code=digest(Path(__file__)))
    manifest=OUT/"config.json"
    if manifest.exists() and json.loads(manifest.read_text())!=config:
        raise RuntimeError("Run directory contains a different experiment.")
    write_json(manifest,config)
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,padding_side="left")
    letters=letter_tokens(tok,{a for q in training+val for a in q["labels"]})
    print(f"{len(val)} validation questions, 7 prompts each, device={device}",flush=True)
    total=[]
    for seed in seeds:
        for arm in arms:
            for n in (1800,1200):
                name=f"{arm}_sft-{seed}"
                folder=OUT/f"{n}-{name}"
                folder.mkdir(exist_ok=True)
                done=folder/"summary.json"
                if not done.exists():
                    print(f"Starting {folder.name}",flush=True)
                    base=AutoModelForCausalLM.from_pretrained(MODEL,dtype=dtype,local_files_only=True,
                                                              attn_implementation="sdpa").to(device)
                    if n==1800 and not (folder/"fitted.json").exists():
                        model=train(base,tok,training,arm=="mixed",seed,args,folder,letters)
                        write_json(folder/"fitted.json",{"adapter_sha256":digest(folder/"adapter/adapter_model.safetensors")})
                    else:
                        source=MAIN/name if n==1200 else folder
                        model=PeftModel.from_pretrained(base,source/"adapter",is_trainable=False)
                    print(f"Evaluating {folder.name}",flush=True)
                    predictions=evaluate(model,tok,val,False,config["eval_batch"],letters)
                    assert len(predictions)==len(val)*7
                    save_csv(folder/"predictions.csv",predictions)
                    stats=summarize(predictions)
                    write_json(done,stats)
                    print(f"Finished {folder.name} {stats[-1]}",flush=True)
                    del model,base
                    gc.collect()
                    if device=="mps":
                        torch.mps.empty_cache()
                total.extend(dict(train_n=n,arm=arm,seed=seed,**r) for r in json.loads(done.read_text()))
                save_csv(OUT/"summary.csv",total)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
