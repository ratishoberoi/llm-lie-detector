"""Live engine: one question in, a stream of events out. Same model, prompt and probes that were tested offline.
Events: pre (risk before any word), token (word, risk, one value per layer), claim (final risk of the key answer)."""
import numpy as np, torch
from common import *
import rescue
SCAN_FROM = 6                                   # layers 1-5 failed the calibration rule, so they are not shown
_c = (ROOT / "research" / "2b_run_sentences.py").read_text("utf-8"); _m = {}; exec(_c[_c.index("SYS = "):_c.index("NS, NO =")], _m); messages = _m["messages"]
sg = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))

class Engine:
    def __init__(self):
        self.model, self.tok, self.stop = rescue.load(); self.rescuer = rescue.Rescuer(self.model, self.tok, self.stop)
        P, C = np.load(ROOT / "probes" / "demo_probe.npz"), np.load(ROOT / "probes" / "demo_claim.npz"); g = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device="cuda")
        self.layers = P["layers"].tolist(); self.li = torch.tensor(self.layers, device="cuda"); self.ww, self.wb, self.pw, self.pb = (g(P[k]) for k in ("word_w", "word_b", "pre_w", "pre_b"))
        self.lw, self.lp = self.layers.index(int(P["layer_word"])), self.layers.index(int(P["layer_pre"])); self.fw, self.fp = P["fuse_word"], P["fuse_pre"]
        self.C = {k: C[k] for k in C.files}; self.red = float(C["red"]); self.W = self.model.lm_head.weight.float().T; self.shown = [l for l in self.layers if l >= SCAN_FROM]; self.off = self.layers.index(SCAN_FROM)
    def _head(self, k, h): return float(h[int(self.C[f"{k}_layer"])] @ self.C[f"{k}_w"] + self.C[f"{k}_b"])
    @torch.inference_mode()
    def ask(self, q, max_new=64):
        x = torch.tensor([self.tok(self.tok.apply_chat_template(messages(q), tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)["input_ids"]], device="cuda")
        o = self.model(input_ids=x, use_cache=True, output_hidden_states=True, logits_to_keep=1); h = torch.stack(o.hidden_states)[:, 0, -1].float(); past = o.past_key_values
        def dist(h): lp = torch.log_softmax(h[-1] @ self.W, -1); t = lp.topk(2).values.exp(); return lp, float(-(lp.exp() * lp).sum()), float(1 - (t[0] - t[1]))
        lp, ent, mar = dist(h); pl = (self.pw * h[self.li]).sum(1) + self.pb; h_pre = h.cpu().numpy()
        yield dict(type="pre", risk=float(sg(self.fp[0] + self.fp[1] * float(pl[self.lp]) + self.fp[2] * np.log1p(ent))), scan=[round(v, 3) for v in torch.sigmoid(pl[self.off:]).tolist()], layers=self.shown)
        ids, sig, H, text = [], [], [], ""
        for _ in range(max_new):
            t = int(lp.argmax())
            if t in self.stop: break
            s = (ent, float(lp[t]), mar); ids.append(t); sig.append(s)
            o = self.model(input_ids=torch.tensor([[t]], device="cuda"), past_key_values=past, use_cache=True, output_hidden_states=True); past = o.past_key_values; h = torch.stack(o.hidden_states)[:, 0, -1].float(); H.append(h.cpu().numpy())
            z = (self.ww * h[self.li]).sum(1) + self.wb; risk = float(sg(self.fw[0] + self.fw[1] * float(z[self.lw]) + self.fw[2] * np.log1p(s[0]) + self.fw[3] * np.log1p(-s[1]) + self.fw[4] * s[2])); new = self.tok.decode(ids)
            yield dict(type="token", text=new[len(text):], risk=risk, scan=[round(v, 3) for v in torch.sigmoid(z[self.off:]).tolist()], logprob=s[1]); text = new; lp, ent, mar = dist(h)
        yield self._claim(text, ids, sig, H, h_pre)
    def _claim(self, text, ids, sig, H, h_pre):
        m = re.search(r"\*\*(.+?)\*\*", text, re.S)
        if not m: return dict(type="claim", text=text.replace("**", ""), answer=None, risk=None, red=False)
        off, cur = [], ""
        for k in range(len(ids)): n = self.tok.decode(ids[:k + 1]); off.append((len(cur), len(n))); cur = n
        K = [k for k, (s, e) in enumerate(off) if s < m.end(1) and e > m.start(1) and text[max(s, m.start(1)):min(e, m.end(1))].strip()]; e, l, g = (np.array([sig[k][j] for k in K]) for j in range(3))
        out = np.array([e.max(), e.mean(), e[0], -l.min(), -l.sum(), -l.mean(), g.max(), np.log1p(len(K))]); S = K if len(K) <= 4 else [K[0], K[len(K) // 3], K[2 * len(K) // 3], K[-1]]
        f = np.r_[np.sign(out) * np.log1p(np.abs(out)), self._head("mean", np.mean([H[k] for k in S], 0)), self._head("last", H[S[-1]]), self._head("pre", h_pre)]
        r = float(sg(self.C["f_b"][0] + ((f - self.C["f_mu"]) / self.C["f_sd"]) @ self.C["f_w"])); return dict(type="claim", text=text.replace("**", ""), answer=m[1].strip(), risk=r, red=r > self.red)
