"""Print a small fixed sample of answers on which the two parsers disagree (answer text only, truncated;
no code, no gold label). Used once to judge which parser reads the answers correctly."""
import glob, json, random, re, sys
sys.path.insert(0, "."); sys.path.insert(0, "eval_data/e16a")
sys.path.insert(0, "../../rStar-XCCD-paper-minimal/rstar-xccd/reproducibility/paper_scoring_v1")
import summarize_baselines as S
import scoring as X
D = "eval_data/paper_prompt_replication"
random.seed(11)
for stem, model, prompt, k in (("hardeval_python_java_codenet", "DeepSeek-Coder-V2-Lite-Instruct", "sp2", 7),
                               ("polyhuman_python_java", "phi-4", "sp2", 6),
                               ("polyhuman_python_java", "Mistral-7B-Instruct-v0.3", "sp1", 4),
                               ("polyhuman_python_java", "DeepSeek-Coder-V2-Lite-Instruct", "sp1", 4)):
    f = sorted(glob.glob(f"{D}/{stem}.jsonl.{model}.{prompt}.nothink.s1.*.jsonl"))[-1]
    dis = []
    for r in map(json.loads, open(f)):
        raw = r.get("raw_output")
        a = None if raw is None else S.parse_output(prompt, S.strip_thinking(raw, False))
        b = X.parse(raw, prompt, False)
        if a != b:
            dis.append((a, b, raw or ""))
    from collections import Counter
    print(f"== {model} {prompt} on {stem}: {len(dis)} disagreements; (broad, explicit) counts {dict(Counter((a, b) for a, b, _ in dis))}")
    for a, b, raw in random.sample(dis, min(k, len(dis))):
        txt = re.sub(r"```.*?(?:```|\Z)", " [code] ", raw, flags=re.S)
        txt = " ".join(txt.split())
        print(f"   broad={a} explicit={b} len={len(raw)} | START: {txt[:170]} | END: {txt[-150:]}")
