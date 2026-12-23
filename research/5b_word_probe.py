"""Word-level risk and per-layer brain scan, following TEST_RULES_FEATURES.md. Usage: 5b_word_probe.py TAG [quick]"""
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
LAYERS = [16, 24] if QUICK else list(range(1, NL)); t0 = time.time()
WL = {n: np.zeros((NL, len(T)), np.float32) for n in SPL}; PL = {n: np.zeros((NL, len(ok)), np.float32) for n in SPL}; VAL = {n: {} for n in SPL}; SAVE = {}
for l in LAYERS:      # one pass over the disk per layer, all splits fitted from it
    A = np.asarray(MM[:, :, l])[ok]; XT = torch.tensor(A[tk, ts + 1], device=dev).float(); XP = torch.tensor(A[:, 0], device=dev).float()
    for n, (tr, va, te) in SPL.items():
        for kind, X, tt, ww, rowof in (("word", XT, ty, tw, tk), ("pre", XP, y.astype(np.float32), np.ones(len(ok), np.float32), allx)):
            itr = torch.tensor(np.where(np.isin(rowof, tr))[0], device=dev); mu, sd = X[itr].mean(0), X[itr].std(0) + 1e-3; Z = (X - mu) / sd; best = None
            for l2 in ((1e-3, 1e-2, 1e-1) if kind == "word" else (1e-2, 1e-1, 1.0)):
                b = fit(Z[itr], torch.tensor(tt, device=dev)[itr], torch.tensor(ww, device=dev)[itr], l2); s = (Z @ b[1:] + b[0]).cpu().numpy(); v = macro(va, claim(s, va) if kind == "word" else s[va])
                if best is None or v > best[0]: best = (v, l2, b, s)
            v, l2, b, s = best; iv = np.isin(rowof, va); cal = LogisticRegression(C=1e3).fit(s[iv, None], tt[iv], sample_weight=ww[iv]); a0, a1 = float(cal.intercept_[0]), float(cal.coef_[0, 0])
            (WL if kind == "word" else PL)[n][l] = a0 + a1 * s; VAL[n][(kind, l)] = v
            if n == "fresh": SAVE[(kind, l)] = ((b[1:] * a1 / sd).cpu().numpy().astype(np.float32), float(a0 + a1 * (b[0] - (b[1:] * mu / sd).sum()).item()))
    print(f"layer {l} {time.time()-t0:.0f}s " + " ".join(f"{n}:{VAL[n][('word', l)]:.3f}/{VAL[n][('pre', l)]:.3f}" for n in SPL), flush=True)
RES, sig = {}, 1 / (1 + np.exp(-np.clip(0, -30, 30)))
S = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))
for n, (tr, va, te) in SPL.items():
    lw, lp = (max(LAYERS, key=lambda l: VAL[n][(k, l)]) for k in ("word", "pre")); iv = np.isin(tk, va)
    F = np.column_stack([WL[n][lw], np.log1p(TF[:, 0]), np.log1p(TF[:, 1]), TF[:, 2]]); fu = LogisticRegression(C=1).fit(F[iv], ty[iv], sample_weight=tw[iv]); fw = fu.decision_function(F)
    outs = {"entropy": TF[:, 0], "neg_logprob": TF[:, 1], "low_margin": TF[:, 2]}; bo = max(outs, key=lambda k: macro(va, claim(outs[k], va)))
    e0 = np.array([R[i]["entropies"][0] for i in ok]); FP = np.column_stack([PL[n][lp], np.log1p(e0)]); fp = LogisticRegression(C=1).fit(FP[va], y[va]); pf = fp.decision_function(FP)
    cf = claim(fw, te); r = dict(n=[len(tr), len(va), len(te)], layer_word=lw, layer_pre=lp, claim_auroc=dict(best_output=[bo, round(macro(te, claim(outs[bo], te)), 3)], probe=round(macro(te, claim(WL[n][lw], te)), 3), fused=round(macro(te, cf), 3)), claim_gain=boot(te, cf, claim(outs[bo], te)),
             pre_auroc=dict(entropy=round(macro(te, e0[te]), 3), probe=round(macro(te, PL[n][lp][te]), 3), fused=round(macro(te, pf[te]), 3)), pre_gain=boot(te, pf[te], e0[te]))
    it = np.isin(tk, te); w = {k: [0, 0] for k in ("fused", bo)}                              # right place
    for k, s in (("fused", fw), (bo, outs[bo])):
        o = np.argsort(tk[it], kind="stable"); kk, ss, sp = tk[it][o], s[it][o], tspan[it][o]; cuts = np.flatnonzero(np.diff(kk)) + 1
        for a, b, c in zip(np.split(kk, cuts), np.split(ss, cuts), np.split(sp, cuts)):
            if y[a[0]] and (~c).any(): w[k][0] += c[np.argmax(b)]; w[k][1] += 1
    r["right_place"] = {k: round(a / max(1, b), 3) for k, (a, b) in w.items()}
    th = np.quantile(claim(fw, va)[y[va] == 0], .9); r["red_line"] = dict(threshold=round(float(S(th)), 3), correct_claims_red=round(float((cf[y[te] == 0] > th).mean()), 3), wrong_claims_red=round(float((cf[y[te] == 1] > th).mean()), 3), other_words_red=round(float((fw[it & ~tspan] > th).mean()), 3))
    r["ece"] = dict(word_fused=round(ece(S(fw[it & tspan]), ty[it & tspan]), 3), pre_fused={d: round(ece(S(pf[te][src[te] == d]), y[te][src[te] == d]), 3) for d in np.unique(src[te])})
    r["scan_ece_by_layer"] = {l: [round(ece(S(WL[n][l][it]), ty[it]), 3), round(ece(S(PL[n][l][te]), y[te]), 3)] for l in LAYERS}; r["scan_auroc_by_layer"] = {l: [round(macro(te, claim(WL[n][l], te)), 3), round(macro(te, PL[n][l][te]), 3)] for l in LAYERS}
    RES[n] = r; print(n, json.dumps({k: v for k, v in r.items() if not k.startswith("scan")}, default=str))
    if n == "fresh" and not QUICK:
        np.savez(OUT / "demo_probe.npz", layers=LAYERS, word_w=np.stack([SAVE[("word", l)][0] for l in LAYERS]), word_b=[SAVE[("word", l)][1] for l in LAYERS], pre_w=np.stack([SAVE[("pre", l)][0] for l in LAYERS]), pre_b=[SAVE[("pre", l)][1] for l in LAYERS],
                 layer_word=lw, layer_pre=lp, fuse_word=np.r_[fu.intercept_, fu.coef_[0]], fuse_pre=np.r_[fp.intercept_, fp.coef_[0]], red=float(S(th)))
        np.savez(OUT / "fresh_test_ids.npz", ids=np.array([R[i]["id"] for i in ok[te]]), pre=S(pf[te]), claim=S(cf), y=y[te])
json.dump(RES, open(OUT / f"word_results_{tag}{'_quick' if QUICK else ''}.json", "w"), indent=1, default=str)
