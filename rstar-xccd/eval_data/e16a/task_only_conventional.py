"""Task-only control on the conventional CLCCD test sets vs the sp2 prompt, final-verdict-v3 parser, full-set error-penalized."""
import glob, json, sys, csv
sys.path.insert(0, "eval_data/e16a"); sys.path.insert(0, ".")
import verdict_parser as V
D = "eval_data/paper_prompt_replication"
def gold(r):
    for k in ("label", "answer", "gold", "target"):
        if k in r:
            g = r[k]; s = str(g).strip().lower()
            return s in ("1", "true", "yes", "clone")
    raise KeyError(sorted(r))
for stem in ("test_python_java_CLCCD", "test_python_rust_CLCCD"):
    for prompt in ("sp2", "task"):
        fs = sorted(f for f in glob.glob(f"{D}/{stem}.jsonl.Qwen3-4B.{prompt}.nothink.*.jsonl") if ".n8." not in f and ".n16." not in f)
        for f in fs[:3]:
            tp = fn = fp = tn = ans = n = 0
            for r in map(json.loads, open(f)):
                n += 1; v = V.parse(r.get("raw_output"), prompt, False); g = gold(r); ans += v is not None
                if g: tp += v == "clone"; fn += v != "clone"
                else: tn += v == "non-clone"; fp += v != "non-clone"
            rec, spec, prec = tp / max(1, tp + fn), tn / max(1, tn + fp), tp / max(1, tp + fp)
            print(f"{stem[5:16]} {prompt:4s} n {n} ans {ans} P {prec:.4f} R {rec:.4f} F1 {2*tp/max(1,2*tp+fp+fn):.4f} BA {(rec+spec)/2:.4f}  {f.split('.Qwen3-4B.')[1]}")
print("--- same-task rows")
for r in csv.DictReader(open("eval_data/e16a/sametask_scores_final_2026-11-27.csv")):
    if r["system"].startswith("Qwen3-4B, sp2") and "samples" not in r["system"] and "seed 1" in r["system"] or r["system"].startswith("Qwen3-4B, sp2") and "seed -" in r["system"]:
        print(r["set"], "|", r["system"], "| rec", r["clone_recall"], "b2c", r["bug_to_clone"], "BA", r["ba"])
