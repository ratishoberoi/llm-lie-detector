"""Build the 5,000-question pilot set: 2,000 PopQA + 2,000 NQ-Open + 1,000 SimpleQA Verified."""
import ast, json, random
import pandas as pd
from huggingface_hub import hf_hub_download
from common import *

def parquet(repo, path):
    return pd.read_parquet(hf_hub_download(repo, path, repo_type="dataset", revision="refs/convert/parquet"))

def as_list(x):
    if isinstance(x, str):
        try: x = json.loads(x)
        except Exception: x = ast.literal_eval(x)
    return [str(a) for a in x]

rng = random.Random(SEED)
rows, seen = [], set()
def add(src, q, golds, group, meta):
    k = norm(q)
    if k in seen: return False
    seen.add(k)
    rows.append(dict(id=f"{src}-{len(rows)}", source=src, question=q.strip(), golds=golds, group=group, meta=meta))
    return True

pop = parquet("akariasai/PopQA", "default/test/0000.parquet")
n = 0
subjects = set()
for r in pop.sample(frac=1, random_state=SEED).itertuples():
    if n == 2000: break
    if r.subj_id in subjects: continue          # one question per subject entity: no entity leakage
    if add("popqa", r.question, as_list(r.possible_answers), f"p{r.subj_id}", dict(prop=r.prop, s_pop=int(r.s_pop))):
        subjects.add(r.subj_id); n += 1

nq = parquet("google-research-datasets/nq_open", "nq_open/train/0000.parquet")
n = 0
for r in nq.sample(frac=1, random_state=SEED).itertuples():
    if n == 2000: break
    n += add("nq", r.question, [str(a) for a in r.answer], f"n{r.Index}", {})

sq = parquet("google/simpleqa-verified", "simpleqa_verified/eval/0000.parquet")
for r in sq.itertuples():
    add("simpleqa", r.problem, [str(r.answer)], f"s{r.Index}", dict(topic=r.topic, answer_type=r.answer_type))

rng.shuffle(rows)
write_jsonl(DATA / "questions.jsonl", rows)
print(pd.Series([r["source"] for r in rows]).value_counts().to_string())
