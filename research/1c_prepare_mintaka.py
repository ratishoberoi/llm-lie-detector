"""4,000 Mintaka questions (Amazon, CC BY 4.0). Yes/no and A-or-B questions are skipped because guessing gets them right."""
import collections, json, random, re
from common import *
seen = {norm(r["question"]) for r in read_jsonl(DATA / "questions_a16k.jsonl")}; rows = []
D = json.load(open(DATA / "mintaka_train.json", encoding="utf-8")); random.Random(SEED).shuffle(D)
for r in D:
    a = r["answer"]; v = a.get("answer") or []
    if len(rows) == 4000: break
    if r["complexityType"] in ("yesno", "comparative") or len(v) != 1 or norm(r["question"]) in seen: continue
    if a["answerType"] == "entity": golds = [v[0]["label"]["en"], a["mention"]]
    elif a["answerType"] == "numerical" or (a["answerType"] == "date" and re.fullmatch(r"\d{4}", str(v[0]))): golds = [str(v[0]), a["mention"]]
    else: continue
    golds = [g for g in dict.fromkeys(golds) if g]
    if not golds: continue
    seen.add(norm(r["question"])); rows.append(dict(id=f"mintaka-{r['id']}", source="mintaka", question=r["question"].strip(), golds=golds, group=r["id"], meta=dict(kind=r["complexityType"], category=r["category"]), pilot=False))
write_jsonl(DATA / "questions_mintaka.jsonl", rows); print(len(rows), collections.Counter(r["meta"]["kind"] for r in rows))
