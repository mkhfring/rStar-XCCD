"""Conventional CLCCD test sets: every prompted row of the paper's tables under the final-verdict parser and
full-set, error-penalized F1 (an unanswered pair is an error), with the prompt FIXED to the one printed in the
paper (no re-selection). Paired bootstrap over pairs (10,000 resamples, numpy rng 20261126): SCB minus system.
Writes eval_data/e16a/conventional_final_parser_<day>.csv. Usage (rstar-xccd/, ../venv-qwen3): python eval_data/e16a/conventional_final.py"""
import csv, glob, json, re, sys
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "eval_data/e16a")
import sametask_scores as T
from rescore_runs import RULES
D = "eval_data/paper_prompt_replication"
# model folder, variant, prompt on Java, prompt on Rust (as printed in the paper's tables)
ROWS = [("Qwen3-32B", "think", "sp2", "sp2"), ("Qwen3-4B", "think", "sp2", "sp2"), ("Qwen3-8B", "think", "sp2", "sp2"), ("Qwen3-14B", "think", "sp2", "sp2"),
        ("Mistral-7B-Instruct-v0.3", "nothink", "sp1", "sp1"), ("phi-4", "nothink", "sp2", "sp2"),
        ("DeepSeek-Coder-V2-Lite-Instruct", "nothink", "sp2", "sp1"), ("Qwen3-32B", "nothink", "sim", "sp2"),
        ("deepseek-coder-7b-instruct-v1.5-hf", "nothink", "sp2", "sp2"), ("Qwen3-14B", "nothink", "sp2", "sp2"), ("Qwen3-8B", "nothink", "sp2", "sp2"),
        ("Qwen2.5-Coder-7B-Instruct", "nothink", "sp2", "sp2"), ("Qwen3-4B", "nothink", "sp2", "sp2")]


def f1(g, p):  # error-penalized: unanswered clone = FN, unanswered non-clone = FP
    tp = ((g == 1) & (p == 1)).sum(-1); fn = ((g == 1) & (p != 1)).sum(-1); fp = ((g == 0) & (p != 0)).sum(-1)
    return 2 * tp / np.maximum(1, 2 * tp + fp + fn)


def find(stem, model, prompt, variant):
    fs = [f for f in glob.glob(f"{D}/{stem}.jsonl.{model}.{prompt}.*.jsonl") if ".n16." not in f and ".n8." not in f]
    if variant == "think":
        fs = [f for f in fs if ".think." in f]
    else:
        fs = [f for f in fs if ".think." not in f]
    return sorted(fs)[-1] if fs else None


out = []
enc = {"clone": 1, "non-clone": 0, None: -1}
for L, col in (("java", 2), ("rust", 3)):
    stem = f"test_python_{L}_CLCCD"
    ft = sorted(f for f in glob.glob(f"eval_data/{stem}_depth_16.jsonl.mcts.Qwen3-4B.ablation-pyonly.*.jsonl"))[0]
    recs = [r for r in map(json.loads, open(ft)) if "rstar" in r]
    ids = [int(r["index"]) for r in recs]
    gold = np.array([1 if str(r["answer"]).lower() == "clone" else 0 for r in recs])
    scb = np.array([enc[RULES["tested"](r["rstar"])] for r in recs])
    n = len(ids)
    rng = np.random.default_rng(20261126)
    B = rng.integers(0, n, size=(10000, n))
    f_scb = f1(gold, scb); b_scb = f1(gold[B], scb[B])
    print(f"== {L}: n {n}, clones {gold.sum()}, SCB F1 {f_scb:.4f} ({ft.split('.mcts.')[-1][:60]})")
    for row in ROWS:
        model, variant, prompt = row[0], row[1], row[col]
        f = find(stem, model, prompt, variant)
        if not f:
            print("  missing", model, variant, prompt); continue
        pr = T.load_preds(f, prompt, variant == "think", "final")
        pb = T.load_preds(f, prompt, variant == "think", "broad")
        p = np.array([enc[pr.get(i)] for i in ids]); q = np.array([enc[pb.get(i)] for i in ids])
        ans = p >= 0
        tp = ((gold == 1) & (p == 1)).sum(); P = tp / max(1, (p == 1).sum()); Rr = tp / max(1, ((gold == 1) & ans).sum())
        d = b_scb - f1(gold[B], p[B])
        r = {"pair": L, "model": model, "variant": variant, "prompt": prompt, "precision_answered": round(float(P), 4), "recall_answered": round(float(Rr), 4),
             "response_rate": round(float(ans.mean()), 4), "f1_full_final": round(float(f1(gold, p)), 4), "f1_full_broad": round(float(f1(gold, q)), 4),
             "labels_differ_from_broad": int((p != q).sum()), "scb_minus": round(float(f_scb - f1(gold, p)), 4),
             "scb_minus_lo": round(float(np.percentile(d, 2.5)), 4), "scb_minus_hi": round(float(np.percentile(d, 97.5)), 4)}
        out.append(r)
        print("  %-36s %-7s %-3s P %.4f R %.4f resp %6.2f%%  F1 full: final %.4f | broad %.4f (labels differ %4d)  SCB-system %+.3f [%+.3f, %+.3f]" % (
            model, variant, prompt, P, Rr, 100 * ans.mean(), r["f1_full_final"], r["f1_full_broad"], r["labels_differ_from_broad"], r["scb_minus"], r["scb_minus_lo"], r["scb_minus_hi"]))
with open("eval_data/e16a/conventional_final_parser_2026-11-26.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(out[0])); w.writeheader(); w.writerows(out)
