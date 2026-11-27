"""Execution without search: development scores and the selection fixed in run_exec_no_search.py (27 Nov 2026).
Balanced accuracy on clones vs same-task negatives of the development hard sets, final-verdict-v3 parser,
unanswered pairs counted as errors. Also the rule-only reference and stage statistics."""
import glob, json, sys
sys.path.insert(0, "eval_data/e16a"); sys.path.insert(0, ".")
import verdict_parser as V
E, D = "eval_data/e16a", "eval_data/paper_prompt_replication"
res = {}
for L in ("java", "rust"):
    stem = f"hard_python_{L}_codenet"
    meta = {int(m["index"]): m for m in map(json.loads, open(f"{E}/{stem}_meta.jsonl"))}
    for var in ("think", "nothink"):
        fs = sorted(glob.glob(f"{D}/{stem}.jsonl.Qwen3-4B.exec.{var}.s1.*.jsonl"))
        if not fs:
            print(L, var, "no file"); continue
        c = {"dec": [0, 0, 0, 0], "rule": [0, 0, 0, 0]}; ans = n_in = n_diff = n_same = n = 0; kinds = {}
        for r in map(json.loads, open(fs[-1])):
            k = meta[int(r["index"])]["kind"]; kinds[k] = kinds.get(k, 0) + 1
            if k != "clone" and not k.startswith("hn"):
                continue
            n += 1; rep = r.get("harness_report") or ""
            n_in += bool(r.get("test_inputs")); n_diff += "-> DIFFERENT" in rep; n_same += "-> SAME" in rep and "-> DIFFERENT" not in rep
            v = V.parse(r.get("raw_output"), "sp2", var == "think"); ans += v is not None
            rule = "non-clone" if "-> DIFFERENT" in rep else "clone"
            for key, pred in (("dec", v), ("rule", rule)):
                if k == "clone": c[key][0 if pred == "clone" else 1] += 1
                else: c[key][3 if pred == "non-clone" else 2] += 1
        out = {}
        for key, (tp, fn, fp, tn) in c.items():
            rec, spec = tp / max(1, tp + fn), tn / max(1, tn + fp); out[key] = (rec, 1 - spec, (rec + spec) / 2)
        res[(L, var)] = out["dec"][2]
        print(f"{L:5s} {var:8s} n {n} kinds {kinds} answered {ans} inputs {n_in} any-DIFFERENT {n_diff} only-SAME {n_same}")
        print(f"      decision : recall {out['dec'][0]:.3f} negatives not rejected {out['dec'][1]:.3f} BA {out['dec'][2]:.3f}")
        print(f"      rule-only: recall {out['rule'][0]:.3f} negatives not rejected {out['rule'][1]:.3f} BA {out['rule'][2]:.3f}")
if len(res) == 4:
    m = {v: (res[("java", v)] + res[("rust", v)]) / 2 for v in ("think", "nothink")}
    sel = "think" if m["think"] > m["nothink"] + 0.005 else "nothink"
    print(f"mean development BA: think {m['think']:.4f}, nothink {m['nothink']:.4f} -> SELECTED: {sel}")
