"""M3b: choose the vote rule for eight thinking samples on the DEVELOPMENT hard set only (hard_python_{L}_codenet).
Problems flagged as possibly accepting several answers are excluded, as for the other development results.
Criterion fixed before running: highest balanced accuracy (unanswered = error); ties -> majority."""
import glob, json, sys
sys.path.insert(0, "."); sys.path.insert(0, "eval_data/e16a")
import summarize_baselines as S
D, E = "eval_data/paper_prompt_replication", "eval_data/e16a"


def vote(v, rule):
    v = [x for x in v if x]
    if not v:
        return None
    if rule == "any-clone":
        return "clone" if "clone" in v else "non-clone"
    if rule == "all-clone":
        return "clone" if all(x == "clone" for x in v) else "non-clone"
    return "clone" if v.count("clone") > v.count("non-clone") else "non-clone"


for L in ("java", "rust"):
    meta = {int(m["index"]): m for m in map(json.loads, open(f"{E}/hard_python_{L}_codenet_meta.jsonl"))}
    f = sorted(glob.glob(f"{D}/hard_python_{L}_codenet.jsonl.Qwen3-4B.sp2.think.s1.n8.*.jsonl"))[-1]
    recs = {int(r["index"]): r for r in map(json.loads, open(f))}
    keep = [i for i in meta if meta[i]["kind"] in ("clone", "hn_output") and str(meta[i].get("multi_answer_suspect")) != "True"]
    nclone = sum(meta[i]["kind"] == "clone" for i in keep)
    nsamp = len(recs[keep[0]].get("raw_outputs", []))
    print(f"{L}: dev same-task pairs kept {len(keep)} (clones {nclone}), samples per record {nsamp}")
    P = {i: [S.parse_output("sp2", S.strip_thinking(o, True)) if o is not None else None for o in recs[i]["raw_outputs"]] for i in keep}
    for rule in ("majority", "any-clone", "all-clone", "first sample"):
        pr = {i: (P[i][0] if rule == "first sample" else vote(P[i], rule)) for i in keep}
        tp = sum(meta[i]["kind"] == "clone" and pr[i] == "clone" for i in keep)
        fn = nclone - tp
        tn = sum(meta[i]["kind"] == "hn_output" and pr[i] == "non-clone" for i in keep)
        fp = len(keep) - nclone - tn
        ba = (tp / (tp + fn) + tn / (tn + fp)) / 2
        print(f"   {rule:13s} BA {ba:.4f}  clone recall {tp / (tp + fn):.3f}  negatives not rejected {fp / (tn + fp):.3f}  unanswered {sum(v is None for v in pr.values())}")
