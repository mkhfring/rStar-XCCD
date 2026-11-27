"""Remove CodeNet submissions that embed a compiled binary as source text.

Found 2026-09-24 while investigating why the rust "hard CodeNet" SFT subset
(eval_data/failed_codenet_python_rust.jsonl) had a near-zero recovery rate:
72/93 of those questions never produced a single MCTS tree node across three
separate mining passes (standard budget x2, wide budget x1). Root cause,
confirmed by inspection: these are cargo-atcoder-bundled Rust submissions
that embed a base64-encoded precompiled binary as a `const BIN: &'static
str` (a real competitive-programming trick to skip recompilation on AtCoder's
judge, nothing to do with this project). Question text balloons to
150k-392k characters -- tens of thousands of tokens -- blowing past
max_model_len (16384) before generation can even start. There is no
"semantic code clone" signal a model can extract from opaque binary noise;
these are not hard questions, they're unanswerable ones, and were being
counted as mining/training failures.

Filter: drop any record whose question text either contains the
cargo-atcoder signature or exceeds a generous length cap (real CodeNet
questions in this pool run ~1-10k chars; 20k is well above any legitimate
submission seen so far, see the report this script writes for the actual
distribution).

Usage:
    python filter_codenet_binary_blobs.py IN.jsonl OUT.jsonl
Writes OUT.jsonl (clean records only) and OUT.jsonl_report (what was
removed and why), mirroring build_failed_dataset.py's report convention.
"""
import argparse
import json

LENGTH_CAP = 20000
SIGNATURES = ("cargo-atcoder", "BIN: &'static str")


def is_binary_blob(question):
    if any(sig in question for sig in SIGNATURES):
        return True
    if len(question) > LENGTH_CAP:
        return True
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    args = ap.parse_args()

    kept = 0
    dropped = []
    with open(args.input, encoding="utf-8") as fin, open(args.output, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "question" not in record:
                continue
            q = record["question"]
            if is_binary_blob(q):
                dropped.append((record.get("index"), len(q)))
                continue
            fout.write(json.dumps(record) + "\n")
            kept += 1

    with open(args.output + "_report", "w", encoding="utf-8") as f:
        f.write(f"Source:  {args.input}\n")
        f.write(f"Filter:  question contains {SIGNATURES!r} OR len(question) > {LENGTH_CAP}\n")
        f.write(f"Kept:    {kept}\n")
        f.write(f"Dropped: {len(dropped)}\n\n")
        f.write("Dropped (index, question_char_len):\n")
        for idx, qlen in dropped:
            f.write(f"  {idx}\t{qlen}\n")

    print(f"{args.input}: kept {kept}, dropped {len(dropped)} binary-blob records -> {args.output}")


if __name__ == "__main__":
    main()
