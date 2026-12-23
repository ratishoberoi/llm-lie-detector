"""Second version of the claim score: one head finds the claim, another judges it, and the pre-answer risk is added.
Chosen on validation data. The test questions were already used once for version 1, which must be said when reporting."""
import json, sys, time
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from common import *
tag, QUICK = sys.argv[1], "quick" in sys.argv; dev = "cuda"
R = read_jsonl(OUT / f"labeled_{tag}.jsonl"); MM = np.load(OUT / f"hidden_{tag}.npy", mmap_mode="r"); NL = MM.shape[2]
ok = [i for i, r in enumerate(R) if r["label"] in ("correct", "wrong") and r["answer"] and r["slots"][0] >= 0]
y = np.array([R[i]["label"] == "wrong" for i in ok]).astype(int); src = np.array([R[i]["source"] for i in ok]); pilot = np.array([bool(R[i].get("pilot")) for i in ok]); ok = np.array(ok); allx = np.arange(len(ok))
# token table: row in ok, slot, is_span, output signals
T = [(k, s, s < 4, R[i]["entropies"][t], -R[i]["logprobs"][t], 1 - R[i]["margins"][t]) for k, i in enumerate(ok) for s, t in enumerate(R[i]["slots"]) if t >= 0]
tk, ts, tspan = (np.array([x[j] for x in T]) for j in range(3)); TF = np.array([x[3:] for x in T], dtype=np.float32); ty = (y[tk] * tspan).astype(np.float32); tw = np.where(tspan, 1.0, .3).astype(np.float32)
print(f"{len(ok)} answers, {len(T)} words, wrong {y.mean():.2f}")
rng = np.random.default_rng(SEED)
def split(pool, frac):
    pick = np.concatenate([rng.permutation(pool[(src[pool] == s) & (y[pool] == c)])[: int(round(frac * ((src[pool] == s) & (y[pool] == c)).sum()))] for s in np.unique(src[pool]) for c in (0, 1)]); return np.setdiff1d(pool, pick), np.sort(pick)
SPL = {}
_, te = split(allx[~pilot], .2); SPL["fresh"] = (*split(np.setdiff1d(allx, te), .2), te)
for d in ("nq", "popqa", "mintaka"):
    if not QUICK: SPL[d] = (*split(allx[src != d], .2), allx[(src == d) & ~pilot])
def fit(X, t, w, l2, it=60):
    b = torch.zeros(X.shape[1] + 1, device=dev, requires_grad=True); opt = torch.optim.LBFGS([b], max_iter=it, history_size=12, line_search_fn="strong_wolfe"); W = w / w.sum()
    def c():
        opt.zero_grad(); l = (torch.nn.functional.binary_cross_entropy_with_logits(X @ b[1:] + b[0], t, reduction="none") * W).sum() + l2 * b[1:].square().sum(); l.backward(); return l
    opt.step(c); return b.detach()
def claim(s, rows):
    """Highest word risk inside the claim, per answer."""
    m = np.isin(tk, rows) & tspan; v = np.full(len(ok), -np.inf); np.maximum.at(v, tk[m], s[m]); return v[rows]
def macro(rows, s): return float(np.mean([roc_auc_score(y[rows][src[rows] == d], s[src[rows] == d]) for d in np.unique(src[rows]) if 0 < y[rows][src[rows] == d].mean() < 1]))
def ece(p, t): b = np.minimum((p * 10).astype(int), 9); return float(sum((b == k).mean() * abs(p[b == k].mean() - t[b == k].mean()) for k in np.unique(b)))
def boot(rows, a, b, n=1000):
    G = [np.where(src[rows] == d)[0] for d in np.unique(src[rows])]; r = np.random.default_rng(1); D = []
    for _ in range(n): i = np.concatenate([r.choice(g, len(g)) for g in G]); D.append(np.mean([roc_auc_score(y[rows][i][src[rows][i] == d], a[i][src[rows][i] == d]) - roc_auc_score(y[rows][i][src[rows][i] == d], b[i][src[rows][i] == d]) for d in np.unique(src[rows])]))
    return [round(float(x), 3) for x in (macro(rows, a) - macro(rows, b), *np.percentile(D, [2.5, 97.5]))]
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

LAYERS = [16, 20] if QUICK else [12, 14, 16, 18, 20, 22, 24, 28]; t0 = time.time()
# Output signals over the WHOLE claim, from every claim token (a stronger baseline than version 1 used)
def outsig(r):
    k = [j for j, z in enumerate(r["kind"]) if z == "span"]; e, l, m = (np.array(r[n])[k] for n in ("entropies", "logprobs", "margins")); return [e.max(), e.mean(), e[0], -l.min(), -l.sum(), -l.mean(), 1 - m.min(), np.log1p(len(k))]
OS = np.array([outsig(R[i]) for i in ok]); OSL = np.sign(OS) * np.log1p(np.abs(OS))
sm = tspan; st = tk[sm]; cnt = np.bincount(st, minlength=len(ok))
C = {n: {} for n in SPL}
for l in LAYERS:
    A = np.asarray(MM[:, :, l])[ok]; XT = torch.tensor(A[tk[sm], ts[sm] + 1], device=dev).float(); XP = torch.tensor(A[:, 0], device=dev).float()
    XM = torch.zeros(len(ok), XT.shape[1], device=dev).index_add_(0, torch.tensor(st, device=dev), XT) / torch.tensor(cnt, device=dev)[:, None]; last = np.zeros(len(ok), int); last[st] = np.arange(len(st)); XL = XT[torch.tensor(last, device=dev)]
    yt = torch.tensor(y, device=dev).float(); one = torch.ones(len(ok), device=dev)
    for n, (tr, va, te) in SPL.items():
        itr = torch.tensor(tr, device=dev)
        for kind, X in (("mean", XM), ("last", XL), ("pre", XP)):
            mu, sd = X[itr].mean(0), X[itr].std(0) + 1e-3; Z = (X - mu) / sd
            for l2 in (1e-2, 1e-1, 1.0):
                b = fit(Z[itr], yt[itr], one[itr], l2); z = (Z @ b[1:] + b[0]).cpu().numpy(); v = macro(va, z[va])
                if v > C[n].get(kind, (0,))[0]: C[n][kind] = (v, l, l2, z, (b[1:] / sd).cpu().numpy(), float((b[0] - (b[1:] * mu / sd).sum()).item()))
    print(f"layer {l} {time.time()-t0:.0f}s", flush=True)
RES = {}
for n, (tr, va, te) in SPL.items():
    def fuse(X): m0, s0 = X[va].mean(0), X[va].std(0) + 1e-9; m = LogisticRegression(C=.1, max_iter=2000).fit((X[va] - m0) / s0, y[va]); return m.decision_function((X - m0) / s0), (m.intercept_, m.coef_[0], m0, s0)
    bj = max(range(OS.shape[1]), key=lambda j: macro(va, OS[va, j])); base = OS[:, bj]; bf, _ = fuse(OSL); P = np.column_stack([C[n][k][3] for k in ("mean", "last", "pre")]); full, par = fuse(np.column_stack([OSL, P])); pj = max(("mean", "last"), key=lambda k: C[n][k][0])
    S = lambda z: 1 / (1 + np.exp(-z)); r = dict(n=[len(tr), len(va), len(te)], chosen={k: v[:3] for k, v in C[n].items()}, auroc=dict(best_output=round(macro(te, base[te]), 3), outputs_fused=round(macro(te, bf[te]), 3), claim_probe=round(macro(te, C[n][pj][3][te]), 3), pre=round(macro(te, C[n]["pre"][3][te]), 3), all=round(macro(te, full[te]), 3)),
        gain_vs_best=boot(te, full[te], base[te]), gain_vs_fused=boot(te, full[te], bf[te]), ece={d: round(ece(S(full[te][src[te] == d]), y[te][src[te] == d]), 3) for d in np.unique(src[te])})
    th = np.quantile(full[va][y[va] == 0], .9); r["red"] = dict(correct=round(float((full[te][y[te] == 0] > th).mean()), 3), wrong=round(float((full[te][y[te] == 1] > th).mean()), 3), threshold=round(float(S(th)), 3))
    RES[n] = r; print(n, json.dumps(r, default=str))
    if n == "fresh" and not QUICK:
        np.savez(OUT / "demo_claim.npz", **{f"{k}_{a}": v for k in ("mean", "last", "pre") for a, v in (("layer", C[n][k][1]), ("w", C[n][k][4]), ("b", C[n][k][5]))}, f_b=par[0], f_w=par[1], f_mu=par[2], f_sd=par[3], red=float(S(th)))
        np.savez(OUT / "fresh_test_ids.npz", ids=np.array([R[i]["id"] for i in ok[te]]), pre=S(C[n]["pre"][3][te]), claim=S(full[te]), y=y[te], red=float(S(th)))
json.dump(RES, open(OUT / f"claim2_results_{tag}.json", "w"), indent=1, default=str)
