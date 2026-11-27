"""Same-task sets: each literature-prompt run under the two answer parsers used in this project.
  broad     the runner's parser with prose fallback (summarize_baselines.py; used for the paper's locked-set table)
  explicit  explicit-answer-v1 (reproducibility/paper_scoring_v1/scoring.py, protocol of 8 Oct 2026)
Both with the full-set, error-penalized convention. Prints BA, clone recall, bug->clone and the response count."""
import glob, json, re, sys
sys.path.insert(0, "."); sys.path.insert(0, "eval_data/e16a")
sys.path.insert(0, "../../rStar-XCCD-paper-minimal/rstar-xccd/reproducibility/paper_scoring_v1")
import summarize_baselines as S
import scoring as X
D, E = "eval_data/paper_prompt_replication", "eval_data/e16a"
NAME = re.compile(r"\.jsonl\.(?P<model>.+?)\.(?P<prompt>task|sp1|sp2)\.(?P<variant>think|nothink)(?:\.s(?P<seed>\d+))?\.(?P<ts>\d{14})\.jsonl$")
for set_name, stem in (("CodeNet Java", "hardeval_python_java_codenet"), ("CodeNet Rust", "hardeval_python_rust_codenet"), ("PolyHuman Java", "polyhuman_python_java")):
    meta = {int(m["index"]): m for m in map(json.loads, open(f"{E}/{stem}_meta.jsonl"))}
    hard = [i for i in meta if meta[i]["kind"] in ("clone", "hn_output")]
    gold = ["clone" if meta[i]["kind"] == "clone" else "non-clone" for i in hard]
    print(f"== {set_name}")
    for f in sorted(glob.glob(f"{D}/{stem}.jsonl.*.jsonl")):
        m = NAME.search(f)
        if not m:
            continue
        th = m["variant"] == "think"
        raw = {int(r["index"]): r.get("raw_output") for r in map(json.loads, open(f))}
        a = [None if raw.get(i) is None else S.parse_output(m["prompt"], S.strip_thinking(raw[i], th)) for i in hard]
        b = [X.parse(raw.get(i), m["prompt"], th) for i in hard]
        ma, mb = X.metrics(gold, a), X.metrics(gold, b)
        ea, eb = ma["error_penalized"], mb["error_penalized"]
        nneg = gold.count("non-clone")
        print(f"  {m['model'][:28]:28s} {m['prompt']} {m['variant']:7s} s{m['seed'] or '-'}  broad: BA {ea['ba']:.3f} rec {ea['recall']:.3f} bug>clone {ma['answered']['fp'] / nneg:.3f} ans {round(ma['response_rate'] * len(gold))}"
              f"  | explicit: BA {eb['ba']:.3f} rec {eb['recall']:.3f} bug>clone {mb['answered']['fp'] / nneg:.3f} ans {round(mb['response_rate'] * len(gold))}  | labels differ {sum(x != y for x, y in zip(a, b))}")
