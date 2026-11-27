"""final-verdict-v3: one answer parser for the prompted baselines (27 Nov 2026).

Existing parsers in this project and what a check of about 100 disagreeing answers showed:
  broad          the runner's parser with a prose fallback (tables of October). Reads some answers that end in
                 "Answer: yes" as non-clone and assigns a label to truncated answers that contain no verdict.
  explicit v1    reproducibility/paper_scoring_v1/scoring.py. Right whenever it returns a label, but returns
                 none for "the answer is 'no'" (no colon), a backticked `no`, "... are not clones."
  explicit v2.1  reproducibility/paper_gpu_reports_v1/scoring_explicit_v2.py (format repair: fenced, boxed and
                 backticked yes/no). Still needs the colon and has no statement rule.
Rule of this parser. explicit v2.1 decides whenever it returns a label (v1 for the "sim" score prompt). Only when
it returns none:
  1. the last "answer / decision / conclusion / verdict ... yes|no" without the colon that the explicit parsers
     require;
  2. otherwise a statement that answers the question the prompt asked, in the last 350 characters or, failing
     that, in the first 250: for sp1 "(not) clones", for the other prompts "(do not) perform the same / a
     similar task"; negated by not / n't / unlikely / cannot / different in the same clause;
  3. otherwise no answer (an error under full-set scoring). Truncated answers without a verdict stay unanswered.
"""
import re
import sys
from pathlib import Path

_REPRO = Path(__file__).resolve().parents[2].parent.parent / "rStar-XCCD-paper-minimal/rstar-xccd/reproducibility"
sys.path.insert(0, str(_REPRO / "paper_scoring_v1"))
sys.path.insert(0, str(_REPRO / "paper_gpu_reports_v1"))
import scoring as _x  # explicit-answer-v1
import scoring_explicit_v2 as _x2  # explicit-answer-v2.1-format-repair

VERSION = "final-verdict-v3"
_TICK = re.compile(r"`\s*(yes|no)\s*`", re.I)
_MARK = re.compile(r"\b(?:final\s+)?(?:answer|decision|conclusion|verdict)\b[^.\n:=]{0,20}?(?:\bis\b|\bwould be\b|\bshould be\b|[:=])\s*[:=]?\s*[\"'(\[]*\s*(yes|no)\b(?!\s+(?:if|otherwise)\b)", re.I)
_STMT = {"sp1": re.compile(r"\bclones?\b", re.I),
         "other": re.compile(r"\bperform(?:s|ing)?\s+(?:a\s+|the\s+|very\s+|exactly\s+the\s+)?(?:same|similar)\s+(?:overall\s+)?tasks?\b", re.I)}
_NEG = re.compile(r"\b(?:not|no|cannot|unlikely|neither|different|distinct|differ)\b|n't", re.I)
_QUESTION = re.compile(r"\b(?:if|whether|determine|check|decide|assess|question)\b", re.I)


def parse(text, prompt="sp2", thinking=False):
    v = _x.parse(text, prompt, thinking) if prompt == "sim" else _x2.parse(text, thinking)
    if v is not None or text is None or prompt == "sim":
        return v
    if thinking or "<think>" in text:
        if "</think>" not in text:
            return None
        text = text.split("</think>", 1)[1]
    text = _TICK.sub(r"\1", text)
    text = re.sub(r"```.*?(?:```|\Z)", " ", text, flags=re.S)
    text = re.sub(r"`[^`\n]*`", " ", text)
    text = re.sub(r"[*_#]", "", text)
    marks = list(_MARK.finditer(text))
    if marks:
        return "clone" if marks[-1].group(1).lower() == "yes" else "non-clone"
    stmt = _STMT["sp1" if prompt == "sp1" else "other"]
    for part in (text[-350:], text[:250]):
        last = None
        for m in stmt.finditer(part):
            start = max(part.rfind(".", 0, m.start()), part.rfind("\n", 0, m.start()), part.rfind(";", 0, m.start())) + 1
            if _QUESTION.search(part[start:m.start()]):
                continue
            last = "non-clone" if _NEG.search(part[start:m.end() + 25]) else "clone"
        if last:
            return last
    return None
