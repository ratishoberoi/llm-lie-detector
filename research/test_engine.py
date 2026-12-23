"""The live engine must give the same answers and risks as the tested offline pipeline."""
import time
import numpy as np
from common import *
from engine import Engine
z = np.load(OUT / "fresh_test_ids.npz"); by = {r["id"]: r for r in read_jsonl(OUT / "labeled_sent.jsonl")}; E = Engine(); D, same, T, pre = [], 0, [], []
for i in np.random.default_rng(3).permutation(len(z["ids"]))[:40]:
    r = by[str(z["ids"][i])]; t = time.time(); ev = []
    for e in E.ask(r["question"]):
        if e["type"] == "pre": T.append(time.time() - t)
        ev.append(e)
    c = ev[-1]; ok = c["answer"] == r["answer"]; same += ok
    if ok: D.append(abs(c["risk"] - z["claim"][i])); pre.append(abs(ev[0]["risk"] - z["pre"][i]))
print(f"same answer {same}/40 | claim risk difference mean {np.mean(D):.3f} max {np.max(D):.3f} | warning shown after {np.median(T)*1000:.0f} ms | scan rows {len(ev[0]['scan'])}")
print("ENGINE CHECK", "PASSED" if same >= 34 and np.mean(D) < .03 else "FAILED")
