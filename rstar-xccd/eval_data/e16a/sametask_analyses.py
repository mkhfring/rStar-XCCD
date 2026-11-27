"""Analyses of the same-task sets from finished runs only (27 Nov 2026; CPU; post-hoc; nothing is selected here).
  1. Operating points: share of clone votes per pair (leaf votes of the frozen harness trees; eight thinking samples),
     thresholded at several levels -> clone recall and share of same-task negatives labelled clone.
  2. Same-task negatives labelled clone or unanswered, by problem difficulty (PolyHuman) and by type of output
     difference (CodeNet), for six systems.
  3. Agreement: for each same-task negative, how many of the 11 systems (run 1) fail to reject it.
  4. Harness-off runs: share of trees in which the model compiled the second program itself.
Usage (rstar-xccd/, ../venv-qwen3): python eval_data/e16a/sametask_analyses.py > eval_data/e16a/sametask_analyses_<date>.txt"""
import collections, glob, json, sys
sys.path.insert(0, "."); sys.path.insert(0, "eval_data/e16a")
import sametask_scores as T
from rescore_runs import RULES
from evaluate_clone_results import node_sort_key, normalize_label
E, D = "eval_data/e16a", "eval_data/paper_prompt_replication"
SETS = [("CodeNet Java", "hardeval_python_java_codenet", "hard-locked", "java"), ("CodeNet Rust", "hardeval_python_rust_codenet", "hard-locked", "rust"),
        ("PolyHuman Java", "polyhuman_python_java", "polyhuman", "java")]
LIT = [("Qwen3-4B thinking", "Qwen3-4B", "sp2", "think"), ("Qwen3-8B thinking", "Qwen3-8B", "sp2", "think"), ("Qwen3-14B thinking", "Qwen3-14B", "sp2", "think"),
       ("Qwen3-32B thinking", "Qwen3-32B", "sp2", "think"), ("phi-4", "phi-4", "sp2", "nothink"), ("Qwen3-4B no thinking", "Qwen3-4B", "sp2", "nothink"),
       ("Qwen2.5-Coder-7B", "Qwen2.5-Coder-7B-Instruct", "sp2", "nothink"), ("DeepSeek-Coder-V2-Lite", "DeepSeek-Coder-V2-Lite-Instruct", "sp2", "nothink"),
       ("Mistral-7B", "Mistral-7B-Instruct-v0.3", "sp1", "nothink")]


def trees(stem, branch):
    fs = sorted(glob.glob(f"{E}/{stem}_depth_16.jsonl.mcts.Qwen3-4B.{branch}.*.jsonl"))
    return {int(r["index"]): r["rstar"] for r in map(json.loads, open(fs[-1])) if r.get("rstar")} if fs else {}


def leaf_votes(tree):
    out = []
    for tag, node in sorted(((t, n) for t, n in tree.items() if node_sort_key(t) is not None), key=lambda kv: node_sort_key(kv[0])):
        lab = normalize_label((node.get("final_answer") or "").strip()) if (node.get("final_answer") or "").strip() else None
        if lab in ("clone", "non-clone"):
            out.append(lab)
    return out


def lit(stem, model, prompt, var, extra=""):
    fs = [f for f in glob.glob(f"{D}/{stem}.jsonl.{model}.{prompt}.{var}.s1{extra}.2*.jsonl")]
    return sorted(fs)[-1] if fs else None


for name, stem, prefix, L in SETS:
    meta = {int(m["index"]): m for m in map(json.loads, open(f"{E}/{stem}_meta.jsonl"))}
    clones = [i for i in meta if meta[i]["kind"] == "clone"]; negs = [i for i in meta if meta[i]["kind"] == "hn_output"]
    print(f"\n######## {name}: {len(clones)} clones, {len(negs)} same-task negatives")
    frozen = trees(stem, f"{prefix}-ext-it8v3")
    # ---- 1. operating points
    f8 = lit(stem, "Qwen3-4B", "sp2", "think", ".n8")
    share = {"Harness configuration (leaf votes)": {i: (lambda v: (v.count("clone") / len(v)) if v else None)(leaf_votes(frozen[i])) for i in frozen}}
    if f8:
        votes = T.load_votes(f8, "sp2", True, "final")
        share["Qwen3-4B thinking, 8 samples"] = {i: (lambda v: (v.count("clone") / len(v)) if v else None)([x for x in votes[i] if x]) for i in votes}
    print("1. operating points: predict clone if the share of clone votes is at least t (pairs without a vote count as errors)")
    for sysname, sh in share.items():
        nv = [len(leaf_votes(frozen[i])) for i in clones + negs if i in frozen] if "Harness" in sysname else [8]
        print(f"   {sysname} (median votes per pair {sorted(nv)[len(nv) // 2]})")
        for t, lab in ((1e-9, "any vote"), (0.25, ">= 25%"), (0.5, ">= 50%"), (0.5001, "> 50%"), (0.75, ">= 75%"), (1.0, "all votes")):
            rec = sum(sh.get(i) is not None and sh[i] >= t for i in clones) / len(clones)
            fpr = sum(sh.get(i) is not None and sh[i] >= t for i in negs) / len(negs)
            un = sum(sh.get(i) is None for i in negs)
            fp_err = (sum(sh.get(i) is not None and sh[i] >= t for i in negs) + un) / len(negs)
            print(f"      t {lab:9s} clone recall {rec:.3f}  negatives labelled clone {fpr:.3f}  BA {(rec + 1 - fp_err) / 2:.3f}")
    # ---- systems for 2 and 3
    S = {"SCB Python-only": {i: RULES["tested"](t) for i, t in trees(stem, f"{prefix}-pyonly").items()},
         "Harness configuration": {i: RULES["current"](t) for i, t in frozen.items()}}
    for lab, model, prompt, var in LIT:
        pr = "sp1" if (model.startswith("DeepSeek-Coder-V2") and name == "CodeNet Rust") else prompt
        f = lit(stem, model, pr, var)
        if f:
            S[lab] = T.load_preds(f, pr, var == "think", "final")
    # ---- 2. by difficulty / difference type
    key = "difficulty" if "PolyHuman" in name else "diff_type"
    groups = collections.defaultdict(list)
    for i in negs:
        g = meta[i].get(key)
        if key == "difficulty" and g not in ("A", "B", "C"):
            g = "D or harder"
        groups[g].append(i)
    cols = ["Harness configuration", "Qwen3-4B thinking", "Qwen3-14B thinking", "phi-4", "SCB Python-only"]
    print(f"2. same-task negatives not rejected, by {key}: " + " | ".join(cols))
    for g in sorted(groups, key=lambda x: (-len(groups[x]), str(x))):
        ix = groups[g]
        print(f"   {str(g):16s} n {len(ix):3d}  " + "  ".join(f"{sum(S[c].get(i) != 'non-clone' for i in ix) / len(ix):.3f}" for c in cols))
    # ---- 3. agreement
    names = list(S)
    k = collections.Counter(sum(S[n].get(i) != "non-clone" for n in names) for i in negs)
    kp = collections.Counter(sum(S[n].get(i) != "non-clone" for n in names if n not in ("SCB Python-only", "Harness configuration")) for i in negs)
    print(f"3. agreement over {len(names)} systems: negatives not rejected by k systems: " + ", ".join(f"k={j}: {k[j]}" for j in range(len(names) + 1)))
    print(f"   prompted systems only (9): not rejected by all 9: {kp[9]}; by at least 7: {sum(kp[j] for j in (7, 8, 9))}; rejected by all 9: {kp[0]}")
    anyrej = sum(any(S[n].get(i) == "non-clone" for n in names) for i in negs)
    cm = collections.Counter(sum(S[n].get(i) == "clone" for n in names) for i in clones)
    print(f"   rejected by at least one of the {len(names)} systems: {anyrej} of {len(negs)}; clones accepted by all {len(names)}: {cm[len(names)]}; by none: {cm[0]}")
    # ---- 4. harness-off run
    off = trees(stem, f"{prefix}-m2-noharness-it8v3")
    if len(off) >= len(meta):
        mark = f"Code 2 ({L.capitalize()}) compiled"
        for kind, ix in (("clone", clones), ("same-task negative", negs)):
            comp = sum(any(mark in ((n.get("text") or "") + (n.get("observation") or "")) for n in off[i].values() if isinstance(n, dict)) for i in ix)
            compf = sum(any(mark in ((n.get("text") or "") + (n.get("observation") or "")) for n in frozen[i].values() if isinstance(n, dict)) for i in ix)
            print(f"4. {kind}: second program compiled in the tree: harness off {comp}/{len(ix)}; frozen {compf}/{len(ix)}; labelled clone: off {sum(RULES['current'](off[i]) == 'clone' for i in ix)}, frozen {sum(RULES['current'](frozen[i]) == 'clone' for i in ix)}")
    else:
        print(f"4. harness-off run not complete on this set ({len(off)} trees)")
