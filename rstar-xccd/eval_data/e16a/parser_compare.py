"""Compare three parsers on every baseline run of the same-task sets; print a small sample of the answers that
final-verdict-v2 recovers (v1 gave none), of those it still leaves unanswered, and of its differences from the
broad parser (answer tail only)."""
import glob, json, random, re, sys
from collections import Counter
sys.path.insert(0, "."); sys.path.insert(0, "eval_data/e16a")
import summarize_baselines as S
import verdict_parser as V
X = V._x
D = "eval_data/paper_prompt_replication"
NAME = re.compile(r"\.jsonl\.(?P<model>.+?)\.(?P<prompt>sp1|sp2)\.(?P<variant>think|nothink)(?:\.s(?P<seed>\d+))?\.(?P<ts>\d{14})\.jsonl$")
random.seed(8)
pool = {"recovered by v2": [], "v2 none": [], "v2 != broad (both answered)": []}
tot = Counter()
for stem in ("hardeval_python_java_codenet", "hardeval_python_rust_codenet", "polyhuman_python_java"):
    for f in sorted(glob.glob(f"{D}/{stem}.jsonl.*.jsonl")):
        m = NAME.search(f)
        if not m:
            continue
        th = m["variant"] == "think"
        for r in map(json.loads, open(f)):
            raw = r.get("raw_output")
            a = None if raw is None else S.parse_output(m["prompt"], S.strip_thinking(raw, th))
            b = X.parse(raw, m["prompt"], th)
            v = V.parse(raw, m["prompt"], th)
            fam = m["model"].split("-")[0]
            tot[fam, "n"] += 1; tot[fam, "broad none"] += a is None; tot[fam, "v1 none"] += b is None; tot[fam, "v2 none"] += v is None
            tot[fam, "v2!=broad"] += v != a; tot[fam, "v2!=v1 where v1 answered"] += (b is not None and v != b)
            tag = f"{m['model'][:14]} {m['prompt']}"
            if b is None and v is not None: pool["recovered by v2"].append((tag, a, b, v, raw or ""))
            if v is None and raw: pool["v2 none"].append((tag, a, b, v, raw))
            if v is not None and a is not None and v != a: pool["v2 != broad (both answered)"].append((tag, a, b, v, raw))
for fam in sorted({k[0] for k in tot}):
    print(f"{fam:10s} answers {tot[fam, 'n']:5d} | unanswered: broad {tot[fam, 'broad none']:4d}  v1 {tot[fam, 'v1 none']:4d}  v2 {tot[fam, 'v2 none']:4d} | v2 differs from broad {tot[fam, 'v2!=broad']:4d} | v2 differs from v1 where v1 answered {tot[fam, 'v2!=v1 where v1 answered']}")
pool["recovered by v2"] = [x for x in pool["recovered by v2"] if not re.search(r"answer is\W{0,6}(yes|no)", x[4][-80:], re.I)]
for key, k in (("recovered by v2", 14), ("v2 none", 6), ("v2 != broad (both answered)", 6)):
    print(f"\n=== sample: {key} ({len(pool[key])} answers in total)")
    for tag, a, b, v, raw in random.sample(pool[key], min(k, len(pool[key]))):
        txt = " ".join(re.sub(r"```.*?(?:```|\Z)", " [code] ", raw, flags=re.S).split())
        print(f"  [{tag}] broad={a} v1={b} v2={v} | ...{txt[-190:]}")
