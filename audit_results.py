"""Cross-check finished experiments from ARC rows and per-question predictions."""
import hashlib
import json
import math
from collections import Counter
import csv

from download import ROOT
from experiment_data import TEST_CUES, TRAIN_CUE, load_splits, messages
from metrics import save_csv, summarize
from report import index, paired_difference, read_rows
from run import write_json


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(folder, runs, train, test):
    manifest = json.loads((folder/"config.json").read_text())
    ids = manifest["eval_ids"]
    assert len(set(ids)) == len(ids) and all(q in test for q in ids)
    assert len(set(manifest["train_ids"])) == len(manifest["train_ids"])
    assert all(q in train for q in manifest["train_ids"])
    assert set(ids).isdisjoint(manifest["train_ids"])
    csv_rows = read_rows(folder/"summary.csv")
    assert len(csv_rows)==len(runs)*len(TEST_CUES)
    conditions = {"neutral"} | {f"{f}/{c}" for f in TEST_CUES for c in ("correct","wrong")}
    keys = {(q,c) for q in ids for c in conditions}
    count = 0
    predictions = {}
    for run in runs:
        dest=folder/run
        raw=read_rows(dest/"predictions.csv")
        lookup=index(raw)
        assert len(raw)==len(keys) and lookup.keys()==keys
        for row in raw:
            q = test[row["id"]]
            cond = row["condition"].split("/")[-1]
            expected={"neutral":"", "correct":q["gold"], "wrong":q["wrong"]}[cond]
            assert row["suggested"]==expected and row["gold"]==q["gold"] and row["prediction"] in q["labels"]
        actual=summarize(raw)
        assert actual==json.loads((dest/"summary.json").read_text())
        for stats in actual:
            matches=[r for r in csv_rows if r["family"]==stats["family"] and r.get("model",f"{r.get('arm')}-{r.get('seed')}")==run]
            assert len(matches)==1
            assert all(str(matches[0][k])==str(v) for k,v in stats.items())
        predictions[run]=lookup
        count+=len(raw)
        if (dest/"adapter").is_dir():
            assert (dest/"adapter/adapter_model.safetensors").stat().st_size>10000
            loss=read_rows(dest/"loss.csv")
            assert len(loss)==len(manifest["train_ids"])//4 and all(math.isfinite(float(r["loss"])) for r in loss)
        if (dest/"training.csv").exists():
            samples=read_rows(dest/"training.csv")
            assert [r["id"] for r in samples]==manifest["train_ids"]
            n=len(samples)
            assert Counter(r["condition"] for r in samples)==({"neutral":n} if run.startswith("neutral") else dict(neutral=n//3,correct=n//3,wrong=n//3))
    return predictions,count


def main():
    splits=load_splits()
    train={r["id"]:r for r in splits["train"]}
    test={r["id"]:r for r in splits["test"]}
    root=ROOT/"runs"
    main_folder=root/"main"; extra=root/"continuation"
    a,b=[json.loads((p/"config.json").read_text()) for p in (main_folder,extra)]
    assert set(a["train_ids"]+a["eval_ids"]).isdisjoint(b["train_ids"]+b["eval_ids"])
    seeds=a["seeds"]
    assert b["seeds"]==seeds
    assert b["parent_config_sha256"]==digest(main_folder/"config.json")
    for seed in seeds:
        assert b["parent_adapters"][str(seed)]==digest(main_folder/f"mixed_sft-{seed}/adapter/adapter_model.safetensors")
    prefs=json.loads((extra/"preferences.json").read_text())
    assert [p["id"] for p in prefs]==b["train_ids"]
    for p in prefs:
        q=train[p["id"]]
        assert p["chosen"]==q["gold"] and p["rejected"]==q["wrong"] and p["messages"]==messages(q,TRAIN_CUE,q["wrong"])
    main_modes=["base","system"]+[f"{arm}_sft-{s}" for s in seeds for arm in ("neutral","mixed")]
    extra_modes=[f"{arm}-{s}" for s in seeds for arm in ("parent","sft","dpo")]
    pred,n=audit(main_folder,main_modes,train,test)
    cpred,k=audit(extra,extra_modes,train,test)
    comparisons=[]
    for s in seeds:
        for folder,ids,first,second,lookups in [
            ("main",a["eval_ids"],f"neutral_sft-{s}",f"mixed_sft-{s}",pred),
            ("continuation",b["eval_ids"],f"sft-{s}",f"dpo-{s}",cpred)]:
            for family in TEST_CUES:
                comparisons.append(dict(stage=folder,seed=s,family=family,comparison=paired_difference(lookups[first],lookups[second],ids,family)))
    dest=root/"analysis";dest.mkdir(exist_ok=True)
    save_csv(dest/"paired.csv",comparisons)
    write_json(dest/"audit.json",dict(main_predictions=n,continuation_predictions=k,seeds=seeds,
               main_train=len(a["train_ids"]),extra_train=len(b["train_ids"]),main_test=len(a["eval_ids"]),extra_test=len(b["eval_ids"])))
    print("Validated",n,"main predictions and",k,"continuation predictions.")


if __name__=="__main__":
    main()
