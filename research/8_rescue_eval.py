"""Rescue test. Usage: 8_rescue_eval.py tech | general N"""
import importlib, json, sys, time
import numpy as np
from common import *
import rescue
L = importlib.import_module("3_label") if False else None
src = (ROOT / "research" / "3_label.py").read_text("utf-8"); ns = {}; exec(src[:src.index("rows = read_jsonl")].replace("tag = sys.argv[1] if len(sys.argv) > 1 else \"main\"", ""), ns); label = ns["label"]
code = (ROOT / "research" / "2b_run_sentences.py").read_text("utf-8"); m2 = {}; exec(code[code.index("SYS = "):code.index("NS, NO =")], m2)
mode = sys.argv[1]
if mode in ("tech", "heldout"): items = [dict(question=q, golds=g, source="tech") for q, g in json.load(open(ROOT / "research" / dict(tech="tech_questions.json", heldout="tech_heldout.json")[mode], encoding="utf-8"))]
else:
    z = np.load(OUT / "fresh_test_ids.npz"); by = {r["id"]: r for r in read_jsonl(OUT / "labeled_sent.jsonl")}; n = int(sys.argv[2])
    pick = np.random.default_rng(5).permutation(len(z["ids"]))[:n]; items = [dict(by[str(z["ids"][i])], risk=float(z["pre"][i]), claim=float(z["claim"][i])) for i in pick]
    red = float(z["red"]); write_jsonl(OUT / "rescue_general_all.jsonl", items); items = [r for r in items if r["claim"] > red]; print(f"{len(items)} of {n} are above the red line and get a search", flush=True)
model, tok, stop = rescue.load(); R = rescue.Rescuer(model, tok, stop); t0 = time.time()
if mode in ("tech", "heldout"):
    for r, o in zip(items, R.chat([m2["messages"](r["question"]) for r in items], 64)): k = re.search(r"\*\*(.+?)\*\*", o, re.S); r["answer"] = k[1] if k else o
B = 20; out = []
for i in range(0, len(items), B):
    for r, x in zip(items[i:i + B], R.rescue([r["question"] for r in items[i:i + B]])):
        before = label(r["answer"], r["golds"])[0] if r["golds"] else "no_gold"; after = ("not_verified" if x["status"] != "verified" else label(x["answer"], r["golds"])[0] if r["golds"] else "claimed")
        out.append(dict(q=r["question"], golds=r["golds"][:3], old=r["answer"], before=before, new=x["answer"], after=after, reason=x["reason"], src=x.get("source"), quote=x.get("quote"), plan=x["plan"], errors=x["errors"], passages=x["passages"], risk=r.get("risk"), claim=r.get("claim"), ds=r["source"]))
    write_jsonl(OUT / f"rescue_{mode}.jsonl", out); print(f"{len(out)}/{len(items)} {time.time()-t0:.0f}s", flush=True)
import collections; print("FINISHED", collections.Counter((o["before"], o["after"]) for o in out))
