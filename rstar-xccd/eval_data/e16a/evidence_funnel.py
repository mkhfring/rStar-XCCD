"""Evidence funnel for the frozen harness-run configuration (M5 of claude_fable_MINIMAL_ONE_WEEK_PLAN_2026-11-26.md).

For every saved search tree of the frozen configuration (branches hard-locked-ext-it8v3 and polyhuman-ext-it8v3)
this counts, per pair, what the harness replay recorded anywhere in the tree:
  replay      at least one harness replay line ("Input i: ... -> VERDICT", rstar_deepthink/agents/step_scoring.py)
  compared    at least one completed comparison, i.e. both programs returned output (SAME or DIFFERENT)
  different   at least one DIFFERENT
and the final label under the frozen aggregation rule (clone-on-disagreement).
Then pairs are grouped by the strongest evidence seen (no completed comparison / only SAME / at least one
DIFFERENT) and the share labelled clone is reported for clones and for same-task negatives separately.
A DIFFERENT verdict is not a verified counterexample: the generated input may be invalid for the problem
(see the manual audit, PM/reproducibility/paper_step3_2026-10-09/manual_review_v1). Counts only; CPU only.

Usage (from rstar-xccd/, ../venv-qwen3):  python eval_data/e16a/evidence_funnel.py [--out FILE.csv]
"""
import argparse
import csv
import glob
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rescore_runs import RULES  # noqa: E402

E = "eval_data/e16a"
SETS = [("CodeNet Java", "hardeval_python_java_codenet", "hard-locked-ext-it8v3"),
        ("CodeNet Rust", "hardeval_python_rust_codenet", "hard-locked-ext-it8v3"),
        ("PolyHuman Java", "polyhuman_python_java", "polyhuman-ext-it8v3")]
LINE = re.compile(r"^Input \d+: .* -> (SAME|DIFFERENT|BOTH FAILED|INCONCLUSIVE)", re.M)
KIND = {"clone": "clone", "hn_output": "same-task negative", "cross": "different-task negative"}


def evidence(tree):
    v = []
    for node in tree.values():
        if isinstance(node, dict):
            for key in ("observation", "text"):
                s = node.get(key) or ""
                i = s.find("[Harness]")
                if i >= 0:
                    v += LINE.findall(s[i:])
                    break
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rows = []
    for set_name, stem, branch in SETS:
        meta = {int(m["index"]): m for m in map(json.loads, open(f"{E}/{stem}_meta.jsonl"))}
        f = sorted(g for g in glob.glob(f"{E}/{stem}_depth_16.jsonl.mcts.Qwen3-4B.{branch}.*.jsonl"))[-1]
        trees = {int(r["index"]): r["rstar"] for r in map(json.loads, open(f)) if "rstar" in r}
        for kind in ("clone", "hn_output", "cross"):
            ix = [i for i in meta if meta[i]["kind"] == kind]
            g = {"none": [], "same_only": [], "different": []}
            replay = events = 0
            tot = {"SAME": 0, "DIFFERENT": 0, "BOTH FAILED": 0, "INCONCLUSIVE": 0}
            for i in ix:
                v = evidence(trees[i]) if i in trees else []
                replay += bool(v); events += len(v)
                for x in v:
                    tot[x] += 1
                cat = "different" if "DIFFERENT" in v else "same_only" if "SAME" in v else "none"
                g[cat].append(RULES["current"](trees[i]) == "clone" if i in trees else False)
            n = len(ix)
            row = {"set": set_name, "kind": KIND[kind], "n": n, "with_replay": replay,
                   "with_completed_comparison": len(g["same_only"]) + len(g["different"]),
                   "with_different": len(g["different"]), "labelled_clone": sum(map(sum, g.values())),
                   "replay_events": events, **{"events_" + k.lower().replace(" ", "_"): t for k, t in tot.items()}}
            for cat, lab in g.items():
                row[f"n_{cat}"] = len(lab)
                row[f"clone_share_{cat}"] = round(sum(lab) / len(lab), 4) if lab else ""
            rows.append(row)
    if args.out:
        with open(args.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        pct = lambda k: f"{r[k]}/{r['n']} ({100 * r[k] / r['n']:.0f}%)"
        sh = lambda c: f"{r['n_' + c]:>3} pairs -> clone {r['clone_share_' + c] if r['clone_share_' + c] != '' else '-'}"
        print(f"{r['set']:15s} {r['kind']:23s} replay {pct('with_replay'):14s} compared {pct('with_completed_comparison'):14s} "
              f"DIFFERENT {pct('with_different'):14s} labelled clone {pct('labelled_clone'):14s} | no comparison: {sh('none')} | "
              f"only SAME: {sh('same_only')} | any DIFFERENT: {sh('different')} | events S/D/BF/I "
              f"{r['events_same']}/{r['events_different']}/{r['events_both_failed']}/{r['events_inconclusive']}")


if __name__ == "__main__":
    main()
