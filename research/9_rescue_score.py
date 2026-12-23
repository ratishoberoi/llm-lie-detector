"""Scores the general rescue run against TEST_RULES_FEATURES.md. Questions below the red line keep their first answer."""
import collections, numpy as np
from common import *
A = read_jsonl(OUT / "rescue_general_all.jsonl"); O = {o["q"]: o for o in read_jsonl(OUT / "rescue_general.jsonl")}; red = float(np.load(OUT / "fresh_test_ids.npz")["red"])
need = [r for r in A if r["claim"] > red]; print(f"searched {len(O)}/{len(need)} needed, of {len(A)} questions", "" if len(O) == len(need) else "** PARTIAL **")
b, a, ver = [], [], collections.Counter()
for r in A:
    x = r["label"] == "correct"; o = O.get(r["question"]); y = x
    if o: ver[(o["before"], o["after"])] += 1; y = x if o["after"] == "not_verified" else o["after"] == "correct"      # an unclear rescue counts as wrong
    b.append(x); a.append(y)
b, a = np.array(b, int), np.array(a, int); fix, brk = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum()); rg = np.random.default_rng(1); D = [(a[i] - b[i]).mean() for i in rg.integers(0, len(a), (4000, len(a)))]
print(f"accuracy {b.mean():.1%} -> {a.mean():.1%} | gain {100*(a-b).mean():+.1f} points, 95% CI {100*np.percentile(D,2.5):+.1f} to {100*np.percentile(D,97.5):+.1f} | fixed {fix}, broken {brk}")
n = sum(v for (p, q), v in ver.items() if q != "not_verified"); c = sum(v for (p, q), v in ver.items() if q == "correct"); print(f"called verified {n}, of which correct {c} | no source found {ver[('wrong','not_verified')]+ver[('correct','not_verified')]}")
print("RULES: gain>=5", 100 * (a - b).mean() >= 5, "| fixed>=3x broken", fix >= 3 * brk and fix > 0, "| fewer searches", len(need) < len(A))
