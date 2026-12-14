"""Offline integrity check and paired scoring. Standard library only."""
from pathlib import Path
from collections import Counter
import json
import sys
import hashlib

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "project"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SRC))
from common import read_jsonl, assess
from prepare import prepare, DATA, digest
from report import score, counts
from subset import pilot_subset
from extend_test import selection
from check_evidence import verify_answer

PILOT = SRC / "runs/pilot"
MORE = SRC / "runs/delivery"
KINDS = {"initial":"初次分析","missing":"材料缺项","supplement":"补充材料",
         "fix":"旧值纠正","supersede":"正式订正","retain":"无证据异议","unreported":"整行缺报"}
NAMES = ("sft", "round-2")


def obj(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def ids(a):
    return [r["id"] for r in a]


def training_checks(rows):
    stats = []
    for name in ("sft","round-1","round-2"):
        d = PILOT / name
        meta = obj(d/"training.json")
        check(digest(d/"adapter_model.safetensors")==meta["adapter_sha256"], name+" adapter")
        check(meta["validation"]["cases"]==6 and meta["trainable_parameters"]==720896, name+" config")
        pairs = [(r["id"],r["gold"]) for r in rows]
        if name != "sft":
            picked = {}
            out = {"candidates":len(rows)}
            for phase in ("direct","hint"):
                pending = [r for r in rows if r["id"] not in picked]
                logs = read_jsonl(d/(phase+".jsonl"))
                check(ids(logs)==ids(pending), name+" order "+phase)
                before = len(picked)
                for r,answer in zip(pending,logs):
                    a=assess(answer["raw"],r)
                    if a["exact"] and a["proof_exact"]:
                        picked[r["id"]] = dict(id=r["id"],phase=phase,target=a["parsed"])
                out[phase] = dict(attempts=len(logs),accepted=len(picked)-before)
            out.update(accepted=len(picked),rejected=len(rows)-len(picked))
            kept=[picked[k] for k in ids(rows) if k in picked]
            check(out==obj(d/"stats.json") and kept==read_jsonl(d/"accepted.jsonl"),name+" selection")
            pairs=[(x["id"],x["target"]) for x in kept]
            stats.append(out)
        check([k for k,t in pairs]==(d/"train_ids.txt").read_text().splitlines(),name+" training IDs")
        h=hashlib.sha256()
        for k,t in pairs:
            h.update((json.dumps([k,t],ensure_ascii=False,separators=(",",":"))+chr(10)).encode())
        check(h.hexdigest()==meta["pairs_sha256"],name+" target fingerprint")
        check(meta["seen"]==meta["distinct"]==len(pairs),name+" sample count")
    return stats


def collect():
    prepare(verify=True)
    cfg = obj(PILOT/"config.json")
    check(all(digest(SRC/k)==v for k,v in cfg["code"].items()),"training source digest")
    check(cfg["pilot"] and cfg["rounds"]==2 and cfg["precision"]=="int8","pilot configuration")
    full = [read_jsonl(DATA/(s+".jsonl")) for s in ("train","valid","test")]
    airports = [{r["airport"] for r in group} for group in full]
    check(len(set.union(*airports))==sum(map(len,airports))==360,"airport overlap")
    train=pilot_subset(full[0],2)
    valid=pilot_subset(full[1],1)
    initial,extra=selection(full[2])
    test=initial+extra
    check(obj(PILOT/"pilot_ids.json")==dict(train=ids(train),valid=ids(valid),test=ids(initial)),"original IDs")
    check(len(set(ids(test)))==21 and Counter(r["kind"] for r in test)==dict.fromkeys(KINDS,3),"test scope")
    plan=obj(MORE/"design.json")
    check(plan["original"]==ids(initial) and plan["extension"]==ids(extra),"extension IDs")
    check(plan["source_manifest"]==cfg["data_sha256"]==digest(DATA/"manifest.json"),"source manifest")
    stages=training_checks(train)
    metrics,logs,pairs,details={},{},{},{}
    for name in NAMES:
        sha=digest(PILOT/name/"adapter_model.safetensors")
        check(plan["adapters"][name]==sha,"frozen weights")
        demo=obj(MORE/("demo-"+name+".json"))
        check(demo["sha256"]==sha and demo["adapter"]==name,"demo weights")
        logs[name]=read_jsonl(PILOT/("eval-"+name+".jsonl"))+read_jsonl(MORE/("extra-"+name+".jsonl"))
        pairs[name]=score(test,logs[name])
        metrics[name]=counts(pairs[name])
        details[name]={k:counts([o for o in pairs[name] if o["kind"]==k]) for k in KINDS}
    check(metrics==obj(MORE/"metrics.json"),"recomputed results mismatch")
    mutual=[(x,y) for x,y in zip(*pairs.values()) if not x["first"] and not y["first"]]
    both=dict(n=len(mutual),sft=sum(x["review"] for x,y in mutual),star=sum(y["review"] for x,y in mutual))
    assisted={}
    for name in NAMES:
        v=Counter()
        for question,reply,state in zip(test,logs[name],pairs[name]):
            raw=reply["review_raw"]
            ack=verify_answer(question["case"]["records"],raw)
            v[ack["status"]]+=1
            chosen=json.dumps(ack["answer"]) if ack["answer"] else raw
            ok=assess(chosen,question)["exact"]
            v["correct"]+=int(ok)
            v["added"]+=int(ok and not state["review"])
            v["lost"]+=int(not ok and state["review"])
        assisted[name]=dict(v)
    return dict(train=train,valid=valid,test=test,logs=logs,outcomes=pairs,metrics=metrics,
                details=details,common=both,stages=stages,posthoc=assisted)


def appendix():
    path=ROOT/"appendix"
    meta=obj(path/"sft/training.json")
    check(digest(path/"sft/adapter_model.safetensors")==meta["adapter_sha256"],"appendix adapter")
    rows=read_jsonl(DATA/"train.jsonl")
    transcript=read_jsonl(path/"round-1/direct.jsonl")
    check(len(rows)==meta["distinct"]==14051 and meta["validation"]["cases"]==2010,"appendix SFT")
    check(len(transcript)==10162 and ids(transcript)==ids(rows[:10162]),"appendix record order")
    scored=[assess(log["raw"],r) for log,r in zip(transcript,rows)]
    return dict(snapshot=len(scored), exact=sum(s["exact"] for s in scored),
                accepted_direct=sum(s["exact"] and s["proof_exact"] for s in scored))


if __name__=="__main__":
    checksums=ROOT/"SHA256SUMS.txt"
    if checksums.exists():
        for entry in checksums.read_text(encoding="utf-8").splitlines():
            sha,path=entry.split("  ",1)
            check(digest(ROOT/path)==sha,"changed file "+path)
    result=collect()
    print("PASS  |  train 14, validation 6, paired test 21, airport-disjoint")
    for n,stage in enumerate(result["stages"],1):
        print("STaR",n,"direct",stage["direct"]["accepted"],"hint",stage["hint"]["accepted"],"accepted",stage["accepted"])
    for name,v in result["metrics"].items():
        print(name,"first",v["first"],"review",v["review"],"fixed",v["fixed"],"broken",v["broken"],"N",v["n"])
    print("Common errors and recoveries",result["common"])
    print("Post-hoc rule assisted (separate):",result["posthoc"])
    print("Unfinished run, training snapshot only:",appendix())
    published=ROOT/"scores.json"
    if published.exists():
        check(obj(published)=={k:result[k] for k in ("metrics","details","common","stages","posthoc")},"report totals")
