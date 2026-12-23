"""20,000 questions: NQ-Open + PopQA + self-built Wikidata facts (popular entities) + SimpleQA Verified. Pilot rows are flagged."""
import json, random, time, urllib.parse, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from common import *

rng = random.Random(SEED)
pilot = read_jsonl(DATA / "questions.jsonl"); rows, seen = [], set()
def add(src, q, golds, group, meta, is_pilot=False, id=None):
    k = norm(q)
    if k in seen or not golds: return False
    seen.add(k); rows.append(dict(id=id or f"{src}-x{len(rows)}", source=src, question=q.strip(), golds=golds, group=group, meta=meta, pilot=is_pilot)); return True
for r in pilot: add(r["source"], r["question"], r["golds"], r["group"], r["meta"], True, r["id"])

P = lambda repo, path: pd.read_parquet(hf_hub_download(repo, path, repo_type="dataset", revision="refs/convert/parquet"))
pop = P("akariasai/PopQA", "default/test/0000.parquet"); used = {r["group"] for r in rows}; names = set()
byq = {norm(q): s for q, s in zip(pop.question, pop.subj)}
names |= {norm(byq[norm(r["question"])]) for r in pilot if r["source"] == "popqa"}
# Lean towards well-known subjects so the model gets more questions right.
key = 3 * np.log(np.log1p(pop.s_pop)) + np.random.default_rng(SEED).gumbel(size=len(pop)); w = pop.iloc[np.argsort(-key.values)]   # weighted order without replacement
n = 0
for r in w.itertuples():
    if n == 5000: break
    g = f"p{r.subj_id}"
    if g in used or norm(r.subj) in names: continue
    if add("popqa", r.question, json.loads(r.possible_answers), g, dict(prop=r.prop, s_pop=int(r.s_pop))): used.add(g); names.add(norm(r.subj)); n += 1
nq = P("google-research-datasets/nq_open", "nq_open/train/0000.parquet")
for r in nq.sample(frac=1, random_state=SEED + 1).itertuples():
    if len(rows) >= 16000: break
    add("nq", r.question, [str(a) for a in r.answer], f"n{r.Index}", {})
rng.shuffle(rows); write_jsonl(DATA / "questions_a16k.jsonl", rows)
d = pd.DataFrame(rows); print(pd.crosstab(d.source, d.pilot, margins=True).to_string())
write_jsonl(DATA / "names_used.jsonl", sorted(names))
