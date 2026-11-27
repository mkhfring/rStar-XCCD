"""Execution without search (WP2.1 of claude_fable_DETAILED_PLAN_2026-11-26.md), written 27 Nov 2026.

A three-stage pipeline with the same model as SCB and no tree search:
  1. one generation with thinking writes at most four test inputs;
  2. the harness runs Code 1 and Code 2 on these inputs (python_tool.auto_compare_code2, the function the
     harness configuration uses for its replays; same limits: 4 inputs, 10 s per run, same verdict words);
  3. one generation decides from the two programs and the harness report.

Protocol, fixed before any run:
  - development: both decision variants (with and without thinking) on the development hard-negative sets
    (eval_data/e16a/hard_python_{java,rust}_codenet.jsonl), stages 1 and 2 shared;
  - selection: the variant with the higher mean balanced accuracy over the two development sets
    (clones against same-task negatives, unanswered pairs counted as errors, final-verdict-v3 parser);
    a tie within 0.005 goes to the variant without thinking (cheaper);
  - evaluation: the selected variant, once, on the locked CodeNet sets and on PolyHuman. Nothing else is tuned.
A rule-only reference (non-clone if any input gives DIFFERENT, else clone) is computed offline from the reports.

Change after the first development pass (27 Nov 2026, before any run on an evaluation set): in that pass the
stage-1 generation used all 8192 new tokens without closing its thinking block for 179 of 500 pairs (91 Java, 88 Rust),
so these pairs had no test input. Stage 1 now makes one more generation without thinking for every pair that has no
test input after the first one, and inputs are no longer taken from an unfinished thinking block. The development pass
was repeated with this change (both decision variants) and the selection rule above is applied to the repeated pass.

Output: eval_data/paper_prompt_replication/<file>.Qwen3-4B.exec.<think|nothink>.s<seed>.<ts>.jsonl, in the format
of run_clccd_paper_prompts.py (raw_output = the decision), plus stage1_raw, test_inputs and harness_report.

Usage (from rstar-xccd/):
  python pure_inference/run_exec_no_search.py --files eval_data/e16a/hard_python_java_codenet.jsonl ... --decide both
  python pure_inference/run_exec_no_search.py --files ... --selftest      # stage 2 only, no model
"""
import argparse
import datetime
import json
import os
import re
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from rstar_deepthink.tools.python_tool import (auto_compare_code2, set_execute_code2,  # noqa: E402
                                               set_rust_crate_check)

QUESTION_RE = re.compile(  # as in run_clccd_paper_prompts.py
    r"Code 1: Python\n```python\n(?P<codeA>.*?)\n```\n\nCode 2: \w[\w+#]*\n```\w*\n(?P<codeB>.*?)\n```", re.DOTALL)
SYSTEM_MSG_FALLBACK = "You are a helpful assistant."
MAX_INPUTS = 4

GEN_QUERY = ("The following two programs read from standard input and write to standard output. Write at most four "
             "test inputs that are valid for the first program and that are most likely to make the two programs print "
             "different output if their behavior differs: boundary values, special cases, and cases in which the two "
             "programs appear to follow different logic. Give each test input in its own block of the form\n"
             "```input\n<text for standard input>\n```\nGive only the input blocks, without expected outputs.")
DECIDE_QUERY = ("Two programs are clones if they print the same output for every valid input of the problem they solve. "
                "Both programs below were run on the same test inputs, and the results follow the code. A result marked "
                "DIFFERENT on a valid input shows that the programs are not clones. Results marked SAME do not prove "
                "that they are clones. Results marked INCONCLUSIVE or BOTH FAILED may come from an invalid input. "
                "Determine whether the two programs are clones. Respond with 'yes' if they are clones or 'no' otherwise.")
INPUT_RE = re.compile(r"```input[ \t]*\n(.*?)```", re.DOTALL)
ANY_BLOCK_RE = re.compile(r"```[\w+#]*[ \t]*\n(.*?)```", re.DOTALL)


def pair_text(query, a, b):  # the user-message layout of run_clccd_paper_prompts.build_user_message
    return f"""{query} \n Code A: ``` {a} ``` \n Code B: ```{b}``` \n"""


def parse_inputs(raw, thinking=True):
    """Test inputs of stage 1: ```input blocks after the thinking block; any fenced block as a fallback."""
    if raw is None or (thinking and "</think>" not in raw):  # no answer, or thinking that used all its tokens
        return []
    text = raw.split("</think>", 1)[1] if "</think>" in raw else raw
    blocks = INPUT_RE.findall(text) or ANY_BLOCK_RE.findall(text)
    out = []
    for b in blocks:
        b = b if b.endswith("\n") else b + "\n"
        if b.strip() and b not in out:
            out.append(b)
    return out[:MAX_INPUTS]


def run_pair(args):
    question, inputs = args
    if not inputs:
        return "No test input was produced, so the programs were not run."
    try:
        with tempfile.TemporaryDirectory(prefix="execns_") as d:
            rep = auto_compare_code2(question, inputs, workdir=d)
    except Exception as e:  # a failure of the sandbox is missing evidence, not a verdict
        return f"The programs could not be run ({type(e).__name__})."
    if not rep:
        return "The programs could not be run."
    rep = rep.replace("[Harness] ", "").replace(" your code used:", ":").replace("on your test inputs", "on the test inputs")
    return rep.replace("Code 1", "Code A").replace("Code 2", "Code B")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--model_dir", default="Qwen3-4B")
    ap.add_argument("--decide", choices=["think", "nothink", "both"], default="both")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max_model_len", type=int, default=32768)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    ap.add_argument("--rust_crate_check", default="strict")  # as in the frozen harness configuration
    ap.add_argument("--selftest", action="store_true", help="stage 2 only on 3 pairs per file with one dummy input")
    args = ap.parse_args()
    set_rust_crate_check(args.rust_crate_check)
    set_execute_code2(True)

    data = {}
    for f in args.files:
        recs = [json.loads(l) for l in open(REPO_ROOT / f, encoding="utf-8") if l.strip()]
        data[f] = [r for r in recs if "question" in r]
    if args.selftest:
        for f, recs in data.items():
            for r in recs[:3]:
                print(f, r["index"], "|", run_pair((r["question"], ["1\n", "5\n1 2 3 4 5\n"]))[:600].replace("\n", " // "))
        return

    from vllm import LLM, SamplingParams
    try:
        from pure_inference.run_clccd_paper_prompts import SYSTEM_MSG
    except Exception:
        SYSTEM_MSG = SYSTEM_MSG_FALLBACK
    llm = LLM(model=str(REPO_ROOT / "models" / args.model_dir), tensor_parallel_size=1, trust_remote_code=True,
              gpu_memory_utilization=0.90, max_model_len=args.max_model_len, dtype="bfloat16", enforce_eager=True)
    tok = llm.get_tokenizer()
    # decoding as in the literature-prompt runs of the same model: thinking 0.6 / 0.95 / 20, 8192 new tokens;
    # without thinking the runner's defaults (0.3, top_p 1.0, 768 new tokens)
    SP = {True: SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=8192, seed=args.seed),
          False: SamplingParams(temperature=0.3, top_p=1.0, top_k=-1, max_tokens=768, seed=args.seed)}

    def chat(user, thinking):
        return tok.apply_chat_template([{"role": "system", "content": SYSTEM_MSG}, {"role": "user", "content": user}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=thinking)

    def generate(users, thinking):
        """One generation per prompt; None for a prompt that does not fit the context."""
        texts = [chat(u, thinking) for u in users]
        keep = [i for i, t in enumerate(texts) if len(tok(t).input_ids) < args.max_model_len - SP[thinking].max_tokens]
        outs = llm.generate([texts[i] for i in keep], SP[thinking])
        res = [None] * len(users)
        for i, o in zip(keep, outs):
            res[i] = o.outputs[0].text
        return res

    ts = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    out_dir = REPO_ROOT / "eval_data" / "paper_prompt_replication"
    for f, recs in data.items():
        codes = [QUESTION_RE.search(r["question"]) for r in recs]
        ok = [i for i, m in enumerate(codes) if m]
        print(f"[{f}] {len(ok)}/{len(recs)} pairs with both programs", flush=True)
        ab = {i: (codes[i]["codeA"], codes[i]["codeB"]) for i in ok}
        s1 = dict(zip(ok, generate([pair_text(GEN_QUERY, *ab[i]) for i in ok], True)))
        inputs = {i: parse_inputs(s1[i]) for i in ok}
        redo = [i for i in ok if not inputs[i]]  # one retry without thinking for pairs that have no test input
        s1b = dict(zip(redo, generate([pair_text(GEN_QUERY, *ab[i]) for i in redo], False)))
        for i in redo:
            inputs[i] = parse_inputs(s1b[i], thinking=False)
        print(f"[{f}] stage 1: {len(redo)} pairs retried without thinking, {sum(bool(inputs[i]) for i in redo)} of them now have inputs", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            reports = dict(zip(ok, ex.map(run_pair, [(recs[i]["question"], inputs[i]) for i in ok])))
        n_in = sum(bool(inputs[i]) for i in ok)
        n_diff = sum("-> DIFFERENT" in reports[i] for i in ok)
        print(f"[{f}] stage 1: inputs for {n_in} pairs; stage 2: a DIFFERENT result for {n_diff} pairs", flush=True)
        for thinking in ([True, False] if args.decide == "both" else [args.decide == "think"]):
            dec = dict(zip(ok, generate([pair_text(DECIDE_QUERY, *ab[i]) + f"\nExecution results:\n{reports[i]}\n" for i in ok], thinking)))
            variant = ("think" if thinking else "nothink") + f".s{args.seed}"
            path = out_dir / f"{Path(f).name}.{args.model_dir}.exec.{variant}.{ts}.jsonl"
            with open(path, "w", encoding="utf-8") as fh:
                for i, r in enumerate(recs):
                    fh.write(json.dumps({"index": r["index"], "question": r["question"], "answer": r["answer"],
                                         "prompt_tag": "exec", "variant": variant, "raw_output": dec.get(i),
                                         "stage1_raw": s1.get(i), "stage1_retry_raw": s1b.get(i), "test_inputs": inputs.get(i),
                                         "harness_report": reports.get(i)}) + "\n")
            print(f"[{f}] wrote {path.name}", flush=True)


if __name__ == "__main__":
    main()
