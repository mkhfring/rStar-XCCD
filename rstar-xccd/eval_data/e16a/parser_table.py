"""Print the seed-1 prompted systems on the same-task sets under the three parsers (reads the CSVs written by
sametask_scores.py --parser v2|broad|v1)."""
import csv, sys
day = sys.argv[1] if len(sys.argv) > 1 else "2026-11-26"
R = {p: {(r["set"], r["system"]): r for r in csv.DictReader(open(f"eval_data/e16a/sametask_scores_{p}_{day}.csv"))} for p in ("final", "broad", "explicit21", "explicit1")}
cur = None
for (st, sy), r in R["final"].items():
    if "rollouts" in sy or "SCB" in sy or not ("seed 1" in sy or "seed -" in sy):
        continue
    if st != cur:
        cur = st
        print(f"== {st}: BA under final-verdict-v3 | broad | explicit-v2.1 | explicit-v1; then for final: recall, bug>clone, answered, harness minus system BA [95% CI]")
    b, x, x1 = R["broad"][(st, sy)], R["explicit21"][(st, sy)], R["explicit1"][(st, sy)]
    print("  %-52s %.3f | %.3f | %.3f | %.3f   rec %.3f b>c %.3f ans %3s  %+.3f [%+.3f, %+.3f]" % (
        sy[:52], float(r["ba"]), float(b["ba"]), float(x["ba"]), float(x1["ba"]), float(r["clone_recall"]), float(r["bug_to_clone"]),
        r["answered_hard"], float(r["ref_minus_ba"]), float(r["ref_minus_ba_lo"]), float(r["ref_minus_ba_hi"])))
