"""Final evaluation, following TEST_RULES.md. Usage: 4b_probe_20k.py PART TAG [TAG ...]   PART = fresh | nq | popqa | wikidata | simpleqa | control"""
import json, os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from common import *
warnings.filterwarnings("ignore")
part, tags = sys.argv[1], sys.argv[2:]; JOBS = int(os.environ.get("PROBE_JOBS", 4)); QUICK = bool(os.environ.get("PROBE_QUICK"))
POS = ["prompt_last", "first_answer", "last_answer", "mean_answer"]
R, loc, MM = [], [], []
for k, t in enumerate(tags):
    MM.append(np.load(OUT / f"hidden_{t}.npy", mmap_mode="r"))
    for i, r in enumerate(read_jsonl(OUT / f"labeled_{t}.jsonl")):
        if r["label"] in ("correct", "wrong"): R.append(r); loc.append((k, i))
loc = np.array(loc); y = np.array([r["label"] == "wrong" for r in R]).astype(int); src = np.array([r["source"] for r in R])
pilot = np.array([bool(r.get("pilot")) for r in R]); Q = [r["question"] for r in R]; allx = np.arange(len(y))
def states(p, l):
    X = np.empty((len(y), MM[0].shape[3]), np.float32)
    for k, m in enumerate(MM): X[loc[:, 0] == k] = m[loc[loc[:, 0] == k, 1], p, l]
    assert np.isfinite(X).all(); return X
def macro(t, s, g):
    v = [roc_auc_score(t[g == k], s[g == k]) for k in np.unique(g) if 0 < t[g == k].mean() < 1]; return float(np.mean(v))
def fit(X, t, l2):
    mu, sd = X.mean(0), X.std(0) + 1e-4; m = LogisticRegression(C=1 / (2 * l2 * len(t)), max_iter=200, tol=1e-3).fit((X - mu) / sd, t)
    return lambda A: m.decision_function((A - mu) / sd)
def embed():
    import torch; from transformers import AutoModel, AutoTokenizer
    n = "sentence-transformers/all-MiniLM-L6-v2"; tk = AutoTokenizer.from_pretrained(n); m = AutoModel.from_pretrained(n).eval(); torch.set_num_threads(3); out = []
    with torch.inference_mode():
        for i in range(0, len(Q), 256):
            b = tk(Q[i:i + 256], padding=True, truncation=True, return_tensors="pt"); h = m(**b).last_hidden_state; k = b["attention_mask"][..., None]
            out.append(torch.nn.functional.normalize((h * k).sum(1) / k.sum(1), dim=-1).numpy())
    return np.concatenate(out)
def feats(r):
    lp, e, m = np.array(r["logprobs"] or [0.0]), np.array(r["entropies"]), np.array(r["margins"])
    return [e[0], m[0], e.mean(), e.max(), m.min(), -lp.mean(), -lp.min(), -lp.sum(), np.log1p(len(lp))]
F = np.array([feats(r) for r in R]); EQ = embed()

rng = np.random.default_rng(SEED)
def split(pool, frac):
    pick = np.concatenate([rng.permutation(pool[(src[pool] == s) & (y[pool] == c)])[: int(round(frac * ((src[pool] == s) & (y[pool] == c)).sum()))] for s in np.unique(src[pool]) for c in (0, 1)])
    return np.setdiff1d(pool, pick), np.sort(pick)
if part in ("fresh", "control"):
    _, te = split(allx[~pilot], .2); rest = np.setdiff1d(allx, te)
else:
    te = allx[(src == part) & (~pilot | (part == "simpleqa"))]; rest = allx[src != part]
tr, va = split(rest, .2); t = y.copy()
if part == "control":
    for s in np.unique(src): ix = np.where(src == s)[0]; t[ix] = rng.permutation(t[ix])

LAYERS = [16, 24] if QUICK else list(range(8, 33, 2))
def probe(positions):
    def one(p, l):
        X = states(p, l); c = []
        for l2 in (.1, 1.0, 10.0): f = fit(X[tr], t[tr], l2); v = f(X[va]); c.append((macro(t[va], v, src[va]), POS[p], l, l2, v, f(X[te])))
        return max(c, key=lambda z: z[0])
    c = Parallel(JOBS, prefer="threads")(delayed(one)(p, l) for p in positions for l in LAYERS); b = max(c, key=lambda z: z[0])
    return b[4], b[5], dict(position=b[1], layer=b[2], l2=b[3], val=round(b[0], 3), curve={POS[p]: [round(z[0], 3) for z in c if z[1] == POS[p]] for p in positions})
def fuse(cv, ct):
    V, W = np.column_stack(cv), np.column_stack(ct); mu, sd = V.mean(0), V.std(0) + 1e-9
    m = LogisticRegression(C=.1, max_iter=2000).fit((V - mu) / sd, t[va]); return m.predict_proba((W - mu) / sd)[:, 1]
pv, pt, i0 = probe([0]); qv, qt, i1 = probe([1, 2, 3])
ev, et = max(((lambda f: (macro(t[va], f(EQ[va]), src[va]), f(EQ[va]), f(EQ[te])))(fit(EQ[tr], t[tr], l)) for l in (1e-4, 1e-3, 1e-2, .1)), key=lambda z: z[0])[1:]
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True); lr = LogisticRegression(max_iter=2000).fit(vec.fit_transform([Q[i] for i in tr]), t[tr])
tv, tt = (lr.decision_function(vec.transform([Q[i] for i in ix])) for ix in (va, te))
a = [macro(t[tr], F[tr, j], src[tr]) for j in range(F.shape[1])]; j = int(np.argmax(np.abs(np.array(a) - .5)))
S = {"pre: entropy": F[te, 0], "pre: question-only": et, "pre: probe": pt, "pre: baselines fused": fuse([F[va, :2], ev, tv], [F[te, :2], et, tt]),
     "pre: probe + baselines": fuse([F[va, :2], ev, tv, pv], [F[te, :2], et, tt, pt]),
     "post: best output signal": F[te, j] * (1 if a[j] >= .5 else -1), "post: probe": qt, "post: baselines fused": fuse([F[va], ev, tv], [F[te], et, tt]),
     "post: probe + baselines": fuse([F[va], ev, tv, qv], [F[te], et, tt, qt])}
T, G = t[te], src[te]
def boot(a, b, mask=None, n=1000):
    m = np.ones(len(T), bool) if mask is None else mask; gs = [np.where((G == k) & m)[0] for k in np.unique(G)]; d = []; r = np.random.default_rng(1)
    for _ in range(n): i = np.concatenate([r.choice(g, len(g)) for g in gs]); d.append(macro(T[i], a[i], G[i]) - macro(T[i], b[i], G[i]))
    return [round(float(x), 3) for x in (macro(T[m], a[m], G[m]) - macro(T[m], b[m], G[m]), *np.percentile(d, [2.5, 97.5]))]
def rec(s): return float(np.mean([np.interp(.1, *roc_curve(T[G == k], s[G == k])[:2]) for k in np.unique(G)]))
def ece(p, g):
    b = np.minimum((p[g] * 10).astype(int), 9); return float(sum((b == k).mean() * abs(p[g][b == k].mean() - T[g][b == k].mean()) for k in np.unique(b)))
low = np.zeros(len(T), bool)
for k in np.unique(G): low[G == k] = S["pre: entropy"][G == k] <= np.median(S["pre: entropy"][G == k])
res = dict(part=part, n=[len(tr), len(va), len(te)], wrong={k: round(float(T[G == k].mean()), 3) for k in map(str, np.unique(G))}, correct_n=int((T == 0).sum()), pre=i0, post=i1,
  auroc={k: dict(macro=round(macro(T, s, G), 3), **{d: round(roc_auc_score(T[G == d], s[G == d]), 3) for d in map(str, np.unique(G))}) for k, s in S.items()},
  recall10={k: round(rec(s), 3) for k, s in S.items()},
  gains={"PRIMARY pre fused - entropy": boot(S["pre: probe + baselines"], S["pre: entropy"]), "pre fused - baselines": boot(S["pre: probe + baselines"], S["pre: baselines fused"]),
         "post fused - best output": boot(S["post: probe + baselines"], S["post: best output signal"]), "post fused - baselines": boot(S["post: probe + baselines"], S["post: baselines fused"]),
         "low-entropy half, pre fused - entropy": boot(S["pre: probe + baselines"], S["pre: entropy"], low)},
  ece={st: {d: round(ece(S[f"{st}: probe + baselines"], G == d), 3) for d in map(str, np.unique(G))} for st in ("pre", "post")})
json.dump(res, open(OUT / f"final_{part}{'_quick' if QUICK else ''}.json", "w"), indent=1); np.savez(OUT / f"final_scores_{part}.npz", te=te, y=T, src=G, **S)
print(json.dumps({k: v for k, v in res.items()}, indent=None)[:200]); print("DONE", part)
