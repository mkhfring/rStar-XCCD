"""Same-task sets: every system under ONE convention (M2/M3 of claude_fable_MINIMAL_ONE_WEEK_PLAN_2026-11-26.md).

Sets: LOCKED CodeNet (hardeval, Java 375 / Rust 90) and LOCKED PolyHuman (Java 750).
Systems: saved search trees (branches given below, aggregation applied offline with rescore_runs.RULES) and
literature-prompt runs in eval_data/paper_prompt_replication/, re-parsed with --parser: final = final-verdict-v3
(eval_data/e16a/verdict_parser.py, primary), explicit21 and explicit1 = the explicit-answer parsers, broad = the runner's parser with prose fallback.
Convention (paper, Section "Scoring and response coverage", full-set, error-penalized):
  clone recall       TP / all clones (an unanswered clone is a miss)
  bug->clone         share of verified same-task negatives PREDICTED clone (actual predictions only), Wilson 95%
  cross->clone       the same for different-task negatives
  F1 / BA / MCC      on clones + same-task negatives; an unanswered negative counts as a false positive
Paired bootstrap by problem (5,000 resamples, numpy rng 20261126): reference system minus each system, BA.
Nothing is selected on these sets. Runs made after the first locked evaluation (October 2026) are post-hoc.

Usage (from rstar-xccd/, ../venv-qwen3):
  python eval_data/e16a/sametask_scores.py [--out eval_data/e16a/sametask_scores_YYYY-MM-DD.csv] [--bootstrap 5000]
"""
import argparse
import os
import csv
import glob
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval_data/e16a"))
S = V = RULES = None  # modules that read raw outputs; imported in main() unless --from-dump is given

E, D = "eval_data/e16a", "eval_data/paper_prompt_replication"
SETS = [("CodeNet Java", "hardeval_python_java_codenet", "hard-locked"),
        ("CodeNet Rust", "hardeval_python_rust_codenet", "hard-locked"),
        ("PolyHuman Java", "polyhuman_python_java", "polyhuman"),
        ("CodeNet Rust, second set", "hardeval2_python_rust_codenet", "hard2-locked")]
# pooled analyses fixed in hardeval2_rust_PLAN.txt before any run on the second set: (first set, second set, name)
POOLED = [("CodeNet Rust", "CodeNet Rust, second set", "CodeNet Rust, both sets pooled")]
# tree systems: label, branch suffix after "<prefix>-", aggregation rule, note
TREES = [("SCB, Python-only (tested non-clone)", "pyonly", "tested", "frozen, first locked evaluation"),
         ("Harness-run, 8 rollouts (clone-on-disagreement)", "ext-it8v3", "current", "frozen, first locked evaluation"),
         ("Harness-run, 8 rollouts (majority)", "ext-it8v3", "majority", "offline re-aggregation"),
         ("M2-A harness OFF, 8 rollouts (clone-on-disagreement)", "m2-noharness-it8v3", "current", "post-hoc"),
         ("M2-A harness OFF, 8 rollouts (majority)", "m2-noharness-it8v3", "majority", "post-hoc"),
         ("M2-B harness on, 2 rollouts, v3 (clone-on-disagreement)", "m2-ext-it2v3", "current", "post-hoc"),
         ("M2-B harness on, 2 rollouts, v3 (majority)", "m2-ext-it2v3", "majority", "post-hoc"),
         ("Harness on, 2 rollouts, v1 scores (clone-on-disagreement)", "ext", "current", "run of 1 Oct 2026"),
         ("Harness-run, 8 rollouts, run 2 (clone-on-disagreement)", "ext-it8v3-s2", "current", "repeat run, seed 2"),
         ("Harness-run, 8 rollouts, run 3 (clone-on-disagreement)", "ext-it8v3-s3", "current", "repeat run, seed 3")]
# reruns of pairs whose execution failed: tree suffix -> (input-stem suffix, branch suffix of the rerun)
RETRY = {"ext-it8v3-s2": [("_s2retry", "ext-it8v3-s2retry")], "m2-ext-it2v3": [("_m2Bretry", "m2-ext-it2v3-retry")],
         "m2-noharness-it8v3": [("_m2Aretry1", "m2-noharness-it8v3-retry"), ("_m2Aretry2", "m2-noharness-it8v3-retry")]}
REF = "Harness-run, 8 rollouts (clone-on-disagreement)"
NAME = re.compile(r"\.jsonl\.(?P<model>.+?)\.(?P<prompt>task|sp1|sp2|sim|reas|inte|sl|task|exec)\.(?P<variant>think|nothink)"
                  r"(?:\.s(?P<seed>\d+))?(?:\.n(?P<n>\d+))?\.(?P<ts>\d{14})\.jsonl$")


def majority(tree):
    """Plain majority over the valid leaf votes (evaluate_clone_results.predict_label, as in rules_table.py)."""
    from evaluate_clone_results import predict_label
    return predict_label(tree, aggregation="majority")


def load_preds(path, prompt, thinking, parser):
    """Predictions of one literature-prompt run under one parser: final = final-verdict-v3 (primary),
    explicit21 / explicit1 = the two explicit-answer parsers, broad = the runner's parser with prose fallback (paper tables of October)."""
    out = {}
    prompt = "sp2" if prompt == "exec" else prompt  # same yes / no answer format
    for r in map(json.loads, open(path)):
        raw = r.get("raw_output")
        if parser == "broad":
            out[int(r["index"])] = None if raw is None else S.parse_output(prompt, S.strip_thinking(raw, thinking))
        elif parser == "final":
            out[int(r["index"])] = V.parse(raw, prompt, thinking)
        elif parser == "explicit21":
            out[int(r["index"])] = V._x.parse(raw, prompt, thinking) if prompt == "sim" else V._x2.parse(raw, thinking)
        else:
            out[int(r["index"])] = V._x.parse(raw, prompt, thinking)
    return out


def load_votes(path, prompt, thinking, parser):
    out = {}
    for r in map(json.loads, open(path)):
        raws = r.get("raw_outputs") or []
        if parser == "broad":
            out[int(r["index"])] = [None if x is None else S.parse_output(prompt, S.strip_thinking(x, thinking)) for x in raws]
        elif parser == "final":
            out[int(r["index"])] = [V.parse(x, prompt, thinking) for x in raws]
        elif parser == "explicit21":
            out[int(r["index"])] = [V._x2.parse(x, thinking) for x in raws]
        else:
            out[int(r["index"])] = [V._x.parse(x, prompt, thinking) for x in raws]
    return out


def vote(v, rule):
    """Combine the answered samples of one pair; no answered sample -> unanswered."""
    v = [x for x in v if x]
    if not v:
        return None
    if rule == "any-clone":
        return "clone" if "clone" in v else "non-clone"
    if rule == "all-clone":
        return "clone" if all(x == "clone" for x in v) else "non-clone"
    return "clone" if v.count("clone") > v.count("non-clone") else "non-clone"


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def cells(meta, p, ix):
    """Per-item error-penalized cells [tp, fn, fp, tn] plus actual clone predictions on negatives."""
    M = np.zeros((len(ix), 5))
    for r, i in enumerate(ix):
        k, v = meta[i]["kind"], p.get(i)
        if k == "clone":
            M[r, 0 if v == "clone" else 1] = 1
        else:
            M[r, 3 if v == "non-clone" else 2] = 1
            M[r, 4] = v == "clone"
    return M


def summary(c):
    tp, fn, fp, tn = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    rec, spec = tp / np.maximum(1, tp + fn), tn / np.maximum(1, tn + fp)
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"rec": rec, "f1": 2 * tp / np.maximum(1, 2 * tp + fp + fn), "ba": (rec + spec) / 2,
            "mcc": np.where(den > 0, (tp * tn - fp * fn) / np.maximum(den, 1e-12), 0.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--parser", default="final", choices=["final", "explicit21", "explicit1", "broad"])
    ap.add_argument("--grep", default=None, help="print only rows whose system name matches this regex")
    ap.add_argument("--dump", default=None, help="write the per-pair predictions of every system to this directory")
    ap.add_argument("--from-dump", default=None, help="score from the files written by --dump; no raw model output is needed")
    args = ap.parse_args()
    rows, store = [], {}
    if not args.from_dump:
        global S, V, RULES
        import summarize_baselines as S
        import verdict_parser as V
        from rescore_runs import RULES
    for set_name, stem, prefix in SETS:
        if args.from_dump:  # the same structure as below, read back from predictions_<stem>.json
            if os.path.exists(f"{args.from_dump}/predictions_{stem}.json"):
                d = json.load(open(f"{args.from_dump}/predictions_{stem}.json"))
                store[set_name] = ({int(i): m for i, m in d["pairs"].items()},
                                   {lab: ({int(i): v for i, v in x["predictions"].items()}, x["note"], x["trees"], x["source_file"])
                                    for lab, x in d["systems"].items()})
            continue
        if not os.path.exists(f"{E}/{stem}_meta.jsonl"):
            continue
        meta = {int(m["index"]): m for m in map(json.loads, open(f"{E}/{stem}_meta.jsonl"))}
        systems = {}
        for label, suffix, rule, note in TREES:
            fs = sorted(glob.glob(f"{E}/{stem}_depth_16.jsonl.mcts.Qwen3-4B.{prefix}-{suffix}.*.jsonl"))
            fs = [f for f in fs if f.endswith(".jsonl")]
            if not fs:
                continue
            t = {int(r["index"]): r["rstar"] for r in map(json.loads, open(fs[-1])) if r.get("rstar")}
            nretry = 0
            if suffix in RETRY and len(t) < len(meta):  # pairs that failed to execute were rerun under the same config
                rs = [g[-1] for g in (sorted(glob.glob(f"{E}/{stem}{a}_depth_16.jsonl.mcts.Qwen3-4B.{prefix}-{b}.*.jsonl")) for a, b in RETRY[suffix]) if g]
                for r in (json.loads(l) for f in rs for l in open(f)):
                    if r.get("rstar") and int(r["index"]) not in t:
                        t[int(r["index"])] = r["rstar"]; nretry += 1
                note = f"{note}; {nretry} pairs rerun after an execution failure"
            if len(t) < len(meta):  # an unfinished run, or one with failed pairs, is not scored
                print(f"  [{set_name}] {label}: incomplete, {len(t)} of {len(meta)} pairs; skipped", file=sys.stderr)
                continue
            fn_ = majority if rule == "majority" else RULES[rule]
            systems[label] = ({i: fn_(t[i]) for i in t}, note, len(t), Path(fs[-1]).name)
        for f in sorted(glob.glob(f"{D}/{stem}.jsonl.*.jsonl")):
            m = NAME.search(f)
            if not m:
                continue
            var = m["variant"]
            if m["n"]:  # several samples per pair: majority is the rule chosen on development data (n8_dev_rule.py)
                votes = load_votes(f, m["prompt"], var == "think", args.parser)
                for rule, note in (("majority", "selected on development data"), ("any-clone", "reference, not selected"), ("all-clone", "reference, not selected")):
                    lab = f"{m['model']}, {m['prompt']}, {'thinking' if var == 'think' else 'no thinking'}, {m['n']} samples ({rule})"
                    systems[lab] = ({i: vote(v, rule) for i, v in votes.items()}, f"literature prompt, parser {args.parser}; {note}", None, Path(f).name)
                continue
            label = f"{m['model']}, {m['prompt']}, {'thinking' if var == 'think' else 'no thinking'}, seed {m['seed'] or '-'}"
            systems[label] = (load_preds(f, m["prompt"], var == "think", args.parser), f"literature prompt, parser {args.parser}",
                              None, Path(f).name)
            if m["prompt"] == "exec":  # reference from the harness reports alone, without the decision generation
                systems[f"{m['model']}, exec rule-only, seed {m['seed'] or '-'}"] = (
                    {int(r["index"]): ("non-clone" if "-> DIFFERENT" in (r.get("harness_report") or "") else "clone") for r in map(json.loads, open(f))},
                    "non-clone if any test input gives DIFFERENT, else clone; reference, no decision generation", None, Path(f).name)
        store[set_name] = (meta, systems)
    if args.dump:  # one file per set: the pairs (identifiers, kind, witness input) and each system's label per pair
        os.makedirs(args.dump, exist_ok=True)
        for set_name, stem, _ in SETS:
            if set_name in store:
                meta, systems = store[set_name]
                json.dump({"set": set_name, "parser": args.parser, "pairs": {str(i): m for i, m in meta.items()},
                           "systems": {lab: {"predictions": {str(i): v for i, v in p.items()}, "note": note, "trees": ntree, "source_file": fname}
                                       for lab, (p, note, ntree, fname) in systems.items()}},
                          open(f"{args.dump}/predictions_{stem}.json", "w"), indent=0)
    for a, b, name in POOLED:  # the same systems on two sets with disjoint problems, scored as one set
        if a in store and b in store:
            (ma, xa), (mb, xb) = store[a], store[b]
            meta = {**{(0, i): m for i, m in ma.items()}, **{(1, i): m for i, m in mb.items()}}
            systems = {}
            for lab in xa:
                if lab in xb:
                    pa, pb = xa[lab][0], xb[lab][0]
                    systems[lab] = ({**{(0, i): v for i, v in pa.items()}, **{(1, i): v for i, v in pb.items()}}, xa[lab][1] + "; pooled",
                                    None if xa[lab][2] is None else xa[lab][2] + xb[lab][2], xa[lab][3] + " + " + xb[lab][3])
            store[name] = (meta, systems)
    for set_name, (meta, systems) in store.items():
        kinds = {k: [i for i in meta if meta[i]["kind"] == k] for k in ("clone", "hn_output", "cross")}
        hard = kinds["clone"] + kinds["hn_output"]
        pids = sorted({meta[i]["p_id1"] for i in hard})
        pos = {p: k for k, p in enumerate(pids)}
        G = np.zeros((len(hard), len(pids)))
        for r, i in enumerate(hard):
            G[r, pos[meta[i]["p_id1"]]] = 1
        W = np.random.default_rng(20261126).multinomial(len(pids), np.full(len(pids), 1 / len(pids)), size=args.bootstrap)
        ref = cells(meta, systems[REF][0], hard) if REF in systems else None
        for label, (p, note, ntree, fname) in systems.items():
            C = cells(meta, p, hard)
            tot = C.sum(0)
            s = {k: float(v) for k, v in summary(tot).items()}
            nneg = len(kinds["hn_output"])
            lo, hi = wilson(tot[4], nneg)
            answered = sum(p.get(i) in ("clone", "non-clone") for i in hard)
            row = {"set": set_name, "system": label, "note": note, "n_clone": len(kinds["clone"]), "n_hard_neg": nneg,
                   "n_cross": len(kinds["cross"]), "answered_hard": answered, "trees_or_rows": ntree if ntree is not None else len(p),
                   "clone_recall": round(s["rec"], 4), "bug_to_clone": round(tot[4] / nneg, 4),
                   "bug_to_clone_lo": round(lo, 4), "bug_to_clone_hi": round(hi, 4),
                   "cross_to_clone": round(sum(p.get(i) == "clone" for i in kinds["cross"]) / max(1, len(kinds["cross"])), 4),
                   "f1": round(s["f1"], 4), "ba": round(s["ba"], 4), "mcc": round(s["mcc"], 4), "file": fname}
            if ref is not None and label != REF:
                per_a, per_b = G.T @ ref[:, :4], G.T @ C[:, :4]
                sa, sb, s0 = summary(W @ per_a), summary(W @ per_b), summary(ref.sum(0))
                for k in ("ba", "f1", "mcc"):
                    d = sa[k] - sb[k]
                    row.update({f"ref_minus_{k}": round(float(s0[k] - s[k]), 4),
                                f"ref_minus_{k}_lo": round(float(np.percentile(d, 2.5)), 4),
                                f"ref_minus_{k}_hi": round(float(np.percentile(d, 97.5)), 4)})
            rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    if args.out:
        with open(args.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, keys, restval=""); w.writeheader(); w.writerows(rows)
    cur = None
    for r in rows:
        if args.grep and not re.search(args.grep, r['system']) and r['system'] != REF:
            continue
        if r["set"] != cur:
            cur = r["set"]
            print(f"== {cur}: clone {r['n_clone']} / same-task negatives {r['n_hard_neg']} / cross {r['n_cross']}")
        d = (f"  ref-BA {r['ref_minus_ba']:+.3f} [{r['ref_minus_ba_lo']:+.3f}, {r['ref_minus_ba_hi']:+.3f}]" if "ref_minus_ba" in r else "")
        print(f"  {r['system'][:62]:62s} rec {r['clone_recall']:.3f} bug>clone {r['bug_to_clone']:.3f} [{r['bug_to_clone_lo']:.2f}, {r['bug_to_clone_hi']:.2f}] "
              f"cross {r['cross_to_clone']:.3f} F1 {r['f1']:.3f} BA {r['ba']:.3f} MCC {r['mcc']:.3f} ans {r['answered_hard']}{d}")


if __name__ == "__main__":
    main()
