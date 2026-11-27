"""Second locked Rust same-task set from the larger pool (WP3.1), 27 Nov 2026.

Same pair construction as split_training_pool.py (clone = first verified Accepted Python + first agreeing Accepted
Rust; same-task negative = the same Python + one verified Wrong Answer Rust program of the same problem, preferring a
difference other than letter case; cross = the same Python + an Accepted Rust program of another problem of the set).
Differences: every usable problem of pool_rust_v2wa300.jsonl goes into the set (no training pool is written), cross
pairs for half of the problems, and the files are named hardeval2_* so that the first locked set is not touched.
LOCK: writes hardeval2_rust_MANIFEST.txt with sha256 of both files. Refuses to overwrite an existing set.
Usage (from rstar-xccd/): python eval_data/e16a/make_rust_v2_set.py
"""
import hashlib, json, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from split_training_pool import SEED, TEMPLATE  # noqa: E402

E, L, Lname = "eval_data/e16a", "rust", "Rust"
POOL = f"{E}/pool_rust_v2wa300.jsonl"
fq, fm, fman = f"{E}/hardeval2_python_rust_codenet.jsonl", f"{E}/hardeval2_python_rust_codenet_meta.jsonl", f"{E}/hardeval2_rust_MANIFEST.txt"
if any(os.path.exists(f) for f in (fq, fm, fman)):
    sys.exit("the second Rust set already exists; it is locked and is not rebuilt")
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
pool = [json.loads(l) for l in open(POOL)]
old = {p for r in map(json.loads, open(f"{E}/hardeval_python_rust_codenet_meta.jsonl")) for p in (r["p_id1"], r["p_id2"])}
assert not old & {r["pid"] for r in pool}, "a problem of the first locked set is in the new pool"
rng = random.Random(f"{SEED}-{L}-v2")
ev = sorted((r for r in pool if not r["multi_answer_suspect"] and r["hns"]), key=lambda r: r["pid"])
rng.shuffle(ev)
pairs = []
for r in ev:
    py, tg = r["pys"][0], r["tgs"][0]
    hn = next((h for h in r["hns"] if h["diff_type"] != "case_only"), r["hns"][0])
    pairs.append({"answer": "clone", "kind": "clone", "p1": r["pid"], "c1": py, "p2": r["pid"], "c2": tg})
    pairs.append({"answer": "non-clone", "kind": "hn_output", "p1": r["pid"], "c1": py, "p2": r["pid"], "c2": [hn["s_id"], hn["code"]],
                  "input": hn["input"], "expected": hn["expected"], "got": hn["got"], "diff_type": hn["diff_type"]})
for r in rng.sample(ev, len(ev) // 2):
    q = rng.choice([x for x in ev if x["pid"] != r["pid"]])
    pairs.append({"answer": "non-clone", "kind": "cross", "p1": r["pid"], "c1": r["pys"][0], "p2": q["pid"], "c2": q["tgs"][0]})
rng.shuffle(pairs)
with open(fq, "w") as wq, open(fm, "w") as wm:
    for i, p in enumerate(pairs):
        wq.write(json.dumps({"index": i, "question": TEMPLATE.format(c1=p["c1"][1], c2=p["c2"][1], Lname=Lname, ltag=L), "answer": p["answer"]}) + "\n")
        m = {"index": i, "answer": p["answer"], "kind": p["kind"], "p_id1": p["p1"], "s_id1": p["c1"][0], "p_id2": p["p2"], "s_id2": p["c2"][0],
             "multi_answer_suspect": False, "max_len": max(len(p["c1"][1]), len(p["c2"][1]))}
        m.update({k: p[k] for k in ("input", "expected", "got", "diff_type") if k in p})
        wm.write(json.dumps(m) + "\n")
kinds = {k: sum(p["kind"] == k for p in pairs) for k in ("clone", "hn_output", "cross")}
longp = len({p["p1"] for p in pairs if p["kind"] != "cross" and max(len(p["c1"][1]), len(p["c2"][1])) > 2994})
with open(fman, "w") as w:
    w.write(f"LOCKED second Rust same-task set, created {time.strftime('%Y-%m-%d %H:%M %Z')} by make_rust_v2_set.py (seed {SEED}-rust-v2). Do not tune against it.\n")
    w.write(f"pairs {len(pairs)} {kinds}; problems {len(ev)}; pool {POOL} ({len(pool)} problems kept by the builder)\n")
    w.write(f"Built after the first locked evaluation and before any model run on these problems; caps: 300 Wrong Answer, 8 Accepted Python, 8 Accepted Rust, 6000 characters. "
            f"{longp} of the {len(ev)} problems involve a program longer than the CLCCD test maximum (2994 chars). No problem of the first locked Rust set.\n")
    w.write(f"sha256 {sha(fq)}  {fq}\nsha256 {sha(fm)}  {fm}\n")
    w.write("problem ids: " + " ".join(sorted(r["pid"] for r in ev)) + "\n")
print(f"second Rust set: {len(pairs)} pairs {kinds} from {len(ev)} problems; {longp} with a program over 2994 chars")
