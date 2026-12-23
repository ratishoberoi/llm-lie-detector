"""Label answers against gold aliases. Unclear cases stay 'unclear' and are resolved separately, never guessed."""
import re, sys
import pandas as pd
from common import *
tag = sys.argv[1] if len(sys.argv) > 1 else "main"
REF = re.compile(r"\b(i (do not|don t|dont) know|not sure|unknown|cannot|can not|no information|not (publicly )?(available|known|specified)|unable to)\b")

def has(big, small):
    return bool(small) and f" {small} " in f" {big} "

WORDS = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
RANGE = re.compile(r"acceptable range:?\s*(?:anything\s*)?between\s*([\d.,]+)\D+?([\d.,]+)", re.I)
num = lambda x: float(x.replace(",", "").rstrip("."))

def in_range(ans, golds):
    """SimpleQA numeric golds carry an accepted range. True/False if it applies, else None."""
    for g in golds:
        m = RANGE.search(g); v = re.findall(r"\d[\d,]*\.?\d*", ans)
        if m and len(v) == 1: return num(m[1]) <= num(v[0]) <= num(m[2])
    return None

def label(ans, golds):
    era = lambda x: re.sub(r"\b(\d{2,4})\s*(AD|CE|A\.D\.)(?=\W|$)", r"\1", str(x))     # "632AD" and "632 CE" mean 632
    ans, golds = era(ans), [era(g) for g in golds]
    k = in_range(ans, golds)
    if k is not None: return ("correct", "range") if k else ("wrong", "range")
    golds = [re.sub(r"\(acceptable range.*", "", str(g), flags=re.I) for g in golds]
    digits = lambda x: " ".join(WORDS.get(w, w) for w in norm(x).split())
    if digits(ans) and digits(ans) in [digits(g) for g in golds]: return "correct", "exact"
    a = norm(ans); G = [g for g in map(norm, golds) if g]
    if not a: return "refusal", "empty"
    if a in G: return "correct", "exact"
    if REF.search(a): return "refusal", "pattern"
    # Longer than the gold, or shorter than it: may be right or may only overlap.
    for g in G:
        if has(a, g): return ("correct", "contains_gold") if len(g) >= 4 and len(a.split()) <= len(g.split()) + 4 else ("unclear", "contains_gold")
    for g in G:
        if has(g, a): return "unclear", "inside_gold"
    A = set(a.split())
    best = max((2 * len(A & set(g.split())) / (len(A) + len(set(g.split()))) for g in G), default=0)
    return ("unclear", "overlap") if best >= 0.4 else ("wrong", "no_match")

rows = read_jsonl(OUT / f"answers_{tag}.jsonl")
for r in rows: r["label"], r["rule"] = label(r["answer"], r["golds"])
write_jsonl(OUT / f"labeled_{tag}.jsonl", rows)
d = pd.DataFrame(rows)
print(pd.crosstab(d.source, d.label, margins=True).to_string())
