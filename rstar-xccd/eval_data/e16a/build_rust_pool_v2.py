"""Second, larger Rust problem pool (WP3.1 of claude_fable_DETAILED_PLAN_2026-11-26.md), 27 Nov 2026.

The first locked Rust set has 36 problems because build_training_pool.py tried at most 8 Wrong Answer
submissions per problem (and 4 Accepted Python / 3 Accepted Rust programs for the oracle). This wrapper runs the
SAME builder and the SAME verification with higher caps:
  Wrong Answer Rust submissions tried per problem: 300 (was 8)
  Accepted Python / Accepted Rust candidates: 8 / 8 (was 4 / 3)
  program length: up to 6000 characters, as for the first locked Rust set
and it also excludes the 36 problems of the first locked Rust set (already evaluated).
Built AFTER the first locked evaluation and BEFORE any model run on the new problems. No model output is used.
Output: eval_data/e16a/pool_rust_v2wa300.jsonl (same record format as pool_rust_len6000.jsonl).
Run: Qwen3/run_build_pool_rust_v2_cpu.sh
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_hard_negatives as B  # noqa: E402
import build_training_pool as T  # noqa: E402

CAPS = {("Rust", "Wrong Answer"): 300, ("Python", "Accepted"): 8, ("Rust", "Accepted"): 8}
_fetch, _excluded = B.fetch, B.excluded_pids


def fetch(con, lang, status, k, max_len=3000):
    return _fetch(con, lang, status, CAPS.get((lang, status), k), max_len)


def excluded_pids():
    out = _excluded()
    for r in map(json.loads, open(f"{B.E}/hardeval_python_rust_codenet_meta.jsonl")):
        out |= {r["p_id1"], r["p_id2"]}
    return out


B.fetch, B.excluded_pids = fetch, excluded_pids
if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--lang", "rust", "--workers", "30", "--max_len", "6000", "--suffix", "_v2wa300"]
    T.main()
