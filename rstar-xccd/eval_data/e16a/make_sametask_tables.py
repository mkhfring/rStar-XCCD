"""LaTeX rows for the same-task tables of the manuscript, from sametask_scores_{parser}_{day}.csv, plus the
PolyHuman public/private split recomputed under the primary parser. Prints to stdout."""
import csv, glob, json, sys
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "eval_data/e16a")
import sametask_scores as T
from rescore_runs import RULES
day = sys.argv[1] if len(sys.argv) > 1 else "2026-11-26"
E, D = "eval_data/e16a", "eval_data/paper_prompt_replication"
R = {p: {(r["set"], r["system"]): r for r in csv.DictReader(open(f"{E}/sametask_scores_{p}_{day}.csv"))} for p in ("final", "broad", "explicit21", "explicit1")}
SETS = ["CodeNet Java", "CodeNet Rust", "PolyHuman Java"]
TEX = {"CodeNet Java": r"\PythonJava{}", "CodeNet Rust": r"\PythonRust{}", "PolyHuman Java": r"\shortstack[l]{\PythonJava{},\\external}"}
# model key, display name, variant text, prompt per set (the development-selected prompt of the conventional tables)
ROWS = [("Qwen3-4B", r"\QwenThreeFour{}", "no thinking", {"CodeNet Java": "sp2", "CodeNet Rust": "sp2", "PolyHuman Java": "sp2"}),
        ("Qwen3-8B", r"\QwenThreeEight{}", "thinking", {s: "sp2" for s in SETS}),
        ("Qwen3-14B", "Qwen3-14B", "thinking", {s: "sp2" for s in SETS}),
        ("Qwen3-32B", "Qwen3-32B", "thinking", {s: "sp2" for s in SETS}),
        ("Qwen2.5-Coder-7B-Instruct", r"\QwenCoderSeven{}", "no thinking", {s: "sp2" for s in SETS}),
        ("DeepSeek-Coder-V2-Lite-Instruct", "DeepSeek-Coder-V2-Lite", "no thinking", {"CodeNet Java": "sp2", "CodeNet Rust": "sp1", "PolyHuman Java": "sp2"}),
        ("Mistral-7B-Instruct-v0.3", "Mistral-7B-v0.3", "no thinking", {s: "sp1" for s in SETS})]
OLD = [("Qwen3-4B", r"\QwenThreeFour{}", "thinking", {s: "sp2" for s in SETS}), ("phi-4", "phi-4", "no thinking", {s: "sp2" for s in SETS})]
key = lambda m, v, pr: f"{m}, {pr}, {v}, seed 1"
f3 = lambda x: f"{float(x):.3f}"
print("%%%% additional prompted systems (tab:sametask-more)")
for s in SETS:
    print(r"\multirow{7}{*}{%s}" % TEX[s])
    for m, name, v, pr in ROWS:
        r = R["final"][(s, key(m, v, pr[s]))]
        print(r" & %s (\texttt{%s}%s) & %s & %s [%.2f, %.2f] & %s & %s & $%+.3f$ [$%+.3f$, $%+.3f$] \\" % (
            name, pr[s], ", thinking" if v == "thinking" else "", f3(r["clone_recall"]), f3(r["bug_to_clone"]), float(r["bug_to_clone_lo"]), float(r["bug_to_clone_hi"]),
            f3(r["cross_to_clone"]), f3(r["ba"]), float(r["ref_minus_ba"]), float(r["ref_minus_ba_lo"]), float(r["ref_minus_ba_hi"])))
    print(r"\addlinespace")
print("%%%% parser sensitivity (tab:parser-sensitivity): BA final | broad | explicit v2.1 | explicit v1, and unanswered same-task pairs under final")
for s in SETS:
    n = None
    print(r"\multirow{9}{*}{%s}" % TEX[s])
    for m, name, v, pr in OLD + ROWS:
        k = (s, key(m, v, pr[s]))
        r = R["final"][k]; n = int(r["n_clone"]) + int(r["n_hard_neg"])
        print(r" & %s (\texttt{%s}%s) & %s & %s & %s & %s & %d \\" % (name, pr[s], ", thinking" if v == "thinking" else "", f3(r["ba"]), f3(R["broad"][k]["ba"]),
                                                                  f3(R["explicit21"][k]["ba"]), f3(R["explicit1"][k]["ba"]), n - int(r["answered_hard"])))
    print(r"\addlinespace")
# ---- PolyHuman public / private split under the primary parser
stem = "polyhuman_python_java"
meta = {int(m["index"]): m for m in map(json.loads, open(f"{E}/{stem}_meta.jsonl"))}
neg = [i for i in meta if meta[i]["kind"] == "hn_output"]
def tree(branch, rule):
    f = sorted(g for g in glob.glob(f"{E}/{stem}_depth_16.jsonl.mcts.Qwen3-4B.{branch}.*.jsonl"))[-1]
    t = {int(r["index"]): r["rstar"] for r in map(json.loads, open(f)) if "rstar" in r}
    return {i: RULES[rule](t[i]) for i in t}
def lit(model, prompt, think):
    f = sorted(glob.glob(f"{D}/{stem}.jsonl.{model}.{prompt}.{'think' if think else 'nothink'}.s1.2*.jsonl"))[-1]
    return T.load_preds(f, prompt, think, "final")
SYS = [("Harness configuration", tree("polyhuman-ext-it8v3", "current")), ("Qwen3-4B thinking", lit("Qwen3-4B", "sp2", True)),
       ("Qwen3-14B thinking", lit("Qwen3-14B", "sp2", True)), ("phi-4", lit("phi-4", "sp2", False)), ("SCB Python-only", tree("polyhuman-pyonly", "tested"))]
rng = np.random.default_rng(20261126)
print("%%%% PolyHuman strata (tab:strata): share of same-task negatives not rejected (unanswered = error), 5,000 problem resamples")
for src, label in (("public", "Public example"), ("private", "Private test only")):
    ix = [i for i in neg if meta[i].get("input_source") == src]
    W = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=5000)  # one negative per problem
    cells = []
    for name, p in SYS:
        x = np.array([p.get(i) != "non-clone" for i in ix], float)
        b = (W @ x) / len(ix)
        cells.append("%.3f [%.3f, %.3f]" % (x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)))
    print(f"{label} & {len(ix)} & " + " & ".join(cells) + r" \\")
print("systems:", [n for n, _ in SYS], "| negatives with other source:", sum(meta[i].get("input_source") not in ("public", "private") for i in neg))
