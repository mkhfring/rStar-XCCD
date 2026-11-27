"""Conventional CLCCD test sets: per-pair predictions of the rows of conventional_final.py, and scoring from them.

  --dump DIR       read the raw outputs and write DIR/predictions_test_python_{java,rust}_CLCCD.json:
                   for every pair its index, gold label and the SHA-256 of each program (no program text), and for every
                   system its label per pair (SCB search trees under every aggregation rule of rescore_runs.RULES;
                   each prompted row under the final-verdict parser and under the parser with a prose fallback).
  --from-dump DIR  recompute the table of conventional_final.py from these files alone and write --out.

Scoring is that of conventional_final.py: full-set, error-penalized F1; paired bootstrap over pairs, 10,000 resamples,
numpy rng 20261126, SCB (tested non-clone) minus system.
Usage (rstar-xccd/): python eval_data/e16a/conventional_export.py --dump D ; python ... --from-dump D --out table.csv
"""
import argparse
import csv
import hashlib
import json
import re
import sys

import numpy as np

ROWS = [("Qwen3-32B", "think", "sp2", "sp2"), ("Qwen3-4B", "think", "sp2", "sp2"), ("Qwen3-8B", "think", "sp2", "sp2"), ("Qwen3-14B", "think", "sp2", "sp2"),
        ("Mistral-7B-Instruct-v0.3", "nothink", "sp1", "sp1"), ("phi-4", "nothink", "sp2", "sp2"),
        ("DeepSeek-Coder-V2-Lite-Instruct", "nothink", "sp2", "sp1"), ("Qwen3-32B", "nothink", "sim", "sp2"),
        ("deepseek-coder-7b-instruct-v1.5-hf", "nothink", "sp2", "sp2"), ("Qwen3-14B", "nothink", "sp2", "sp2"), ("Qwen3-8B", "nothink", "sp2", "sp2"),
        ("Qwen2.5-Coder-7B-Instruct", "nothink", "sp2", "sp2"), ("Qwen3-4B", "nothink", "sp2", "sp2")]
QUESTION_RE = re.compile(r"Code 1: Python\n```python\n(?P<codeA>.*?)\n```\n\nCode 2: \w[\w+#]*\n```\w*\n(?P<codeB>.*?)\n```", re.DOTALL)
ENC = {"clone": 1, "non-clone": 0, None: -1}


def f1(g, p):  # error-penalized: unanswered clone = FN, unanswered non-clone = FP
    tp = ((g == 1) & (p == 1)).sum(-1); fn = ((g == 1) & (p != 1)).sum(-1); fp = ((g == 0) & (p != 0)).sum(-1)
    return 2 * tp / np.maximum(1, 2 * tp + fp + fn)


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def find(glob, stem, model, prompt, variant):  # as in conventional_final.py
    fs = [f for f in glob.glob(f"eval_data/paper_prompt_replication/{stem}.jsonl.{model}.{prompt}.*.jsonl") if ".n16." not in f and ".n8." not in f]
    fs = [f for f in fs if (".think." in f) == (variant == "think")]
    return sorted(fs)[-1] if fs else None


def dump(out_dir):
    import glob
    import os
    sys.path.insert(0, "."); sys.path.insert(0, "eval_data/e16a")
    import sametask_scores as T
    from rescore_runs import RULES
    T.S, T.V = __import__("summarize_baselines"), __import__("verdict_parser")
    os.makedirs(out_dir, exist_ok=True)
    for L, col in (("java", 2), ("rust", 3)):
        stem = f"test_python_{L}_CLCCD"
        ft = sorted(glob.glob(f"eval_data/{stem}_depth_16.jsonl.mcts.Qwen3-4B.ablation-pyonly.*.jsonl"))[0]
        recs = [r for r in map(json.loads, open(ft)) if "rstar" in r]
        pairs, systems = {}, {}
        for r in recs:
            m = QUESTION_RE.search(r["question"])
            pairs[str(int(r["index"]))] = {"answer": str(r["answer"]).lower(), "sha256_python": sha(m["codeA"]) if m else None,
                                           "sha256_other": sha(m["codeB"]) if m else None}
        for rule, fn in RULES.items():
            systems[f"SCB search trees, rule {rule}"] = {"predictions": {str(int(r["index"])): fn(r["rstar"]) for r in recs},
                                                         "source_file": ft.split("/")[-1]}
        for row in ROWS:
            model, variant, prompt = row[0], row[1], row[col]
            f = find(glob, stem, model, prompt, variant)
            if not f:
                continue
            for parser in ("final", "broad"):
                pr = T.load_preds(f, prompt, variant == "think", parser)
                systems[f"{model}|{variant}|{prompt}|{parser}"] = {"predictions": {str(i): pr.get(int(i)) for i in pairs},
                                                                   "source_file": f.split("/")[-1]}
        json.dump({"set": stem, "pairs": pairs, "systems": systems}, open(f"{out_dir}/predictions_{stem}.json", "w"), indent=0)
        print(stem, len(pairs), "pairs,", len(systems), "systems")


def score(dump_dir, out):
    rows = []
    for L, col in (("java", 2), ("rust", 3)):
        d = json.load(open(f"{dump_dir}/predictions_test_python_{L}_CLCCD.json"))
        ids = list(d["pairs"])
        gold = np.array([1 if d["pairs"][i]["answer"] == "clone" else 0 for i in ids])
        scb = np.array([ENC[d["systems"]["SCB search trees, rule tested"]["predictions"][i]] for i in ids])
        n = len(ids)
        B = np.random.default_rng(20261126).integers(0, n, size=(10000, n))
        f_scb, b_scb = f1(gold, scb), f1(gold[B], scb[B])
        for row in ROWS:
            model, variant, prompt = row[0], row[1], row[col]
            if f"{model}|{variant}|{prompt}|final" not in d["systems"]:
                continue
            p = np.array([ENC[d["systems"][f"{model}|{variant}|{prompt}|final"]["predictions"][i]] for i in ids])
            q = np.array([ENC[d["systems"][f"{model}|{variant}|{prompt}|broad"]["predictions"][i]] for i in ids])
            ans = p >= 0
            tp = ((gold == 1) & (p == 1)).sum(); P = tp / max(1, (p == 1).sum()); Rr = tp / max(1, ((gold == 1) & ans).sum())
            dd = b_scb - f1(gold[B], p[B])
            rows.append({"pair": L, "model": model, "variant": variant, "prompt": prompt, "precision_answered": round(float(P), 4),
                         "recall_answered": round(float(Rr), 4), "response_rate": round(float(ans.mean()), 4),
                         "f1_full_final": round(float(f1(gold, p)), 4), "f1_full_broad": round(float(f1(gold, q)), 4),
                         "labels_differ_from_broad": int((p != q).sum()), "scb_minus": round(float(f_scb - f1(gold, p)), 4),
                         "scb_minus_lo": round(float(np.percentile(dd, 2.5)), 4), "scb_minus_hi": round(float(np.percentile(dd, 97.5)), 4)})
        print(f"{L}: n {n}, SCB F1 (tested non-clone) {f_scb:.4f}")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump"); ap.add_argument("--from-dump"); ap.add_argument("--out", default="conventional_table.csv")
    a = ap.parse_args()
    if a.dump:
        dump(a.dump)
    if a.from_dump:
        score(a.from_dump, a.out)
