"""Full-sentence answers. The model marks its key answer with ** **, which tells us exactly which words carry the claim.
Saves all layers for: last prompt token, up to 4 answer-span tokens, up to 4 other tokens."""
import argparse, random, time
from collections import defaultdict
import numpy as np, torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from common import *
ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--batch", type=int, default=48)
ap.add_argument("--tag", default="sent"); ap.add_argument("--questions", default="questions_all.jsonl"); a = ap.parse_args()
SYS = "Answer the question in one short, complete sentence. Put only the key answer itself between double asterisks, like **this**."
SHOTS = [("Who wrote the play Hamlet?", "The play Hamlet was written by **William Shakespeare**."),
         ("In what year did the Titanic sink?", "The Titanic sank in the year **1912**."),
         ("What genre is Kind of Blue?", "Kind of Blue is an album in the genre of **jazz**.")]
def messages(q): return [{"role": "system", "content": SYS}] + [m for u, v in SHOTS for m in ({"role": "user", "content": u}, {"role": "assistant", "content": v})] + [{"role": "user", "content": q}]
NS, NO = 4, 4                                   # span tokens, other tokens
qs = read_jsonl(DATA / a.questions); qs = random.Random(1).sample(qs, a.limit) if a.limit else qs
tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
model = AutoModelForImageTextToText.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16, device_map="cuda").eval()
W = model.lm_head.weight.float().T
ids = [tok(tok.apply_chat_template(messages(q["question"]), tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)["input_ids"] for q in qs]
stop = [t for t in {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")} if t is not None]; pad = tok.pad_token_id
B = defaultdict(list); [B[len(x)].append(i) for i, x in enumerate(ids)]
batches = [b[k:k + a.batch] for _, b in sorted(B.items()) for k in range(0, len(b), a.batch)]

def spans(t):
    """Token -> 'span' | 'mark' | 'other', from character offsets of the first **...** pair."""
    text, off = "", []
    for k in range(len(t)): n = tok.decode(t[:k + 1]); off.append((len(text), len(n))); text = n
    m = re.search(r"\*\*(.+?)\*\*", text, re.S)
    if not m: return text, None, ["other"] * len(t)
    kind = ["span" if s < m.end(1) and e > m.start(1) and text[max(s, m.start(1)):min(e, m.end(1))].strip() else "mark" if s < m.end() and e > m.start() else "other" for s, e in off]
    return text, m[1].strip(), kind

hp, pp = OUT / f"hidden_{a.tag}.npy", OUT / f"partial_{a.tag}.jsonl"; H, recs = None, [None] * len(qs)
if hp.exists() and pp.exists():
    H = np.lib.format.open_memmap(hp, mode="r+")
    for r in read_jsonl(pp): recs[r["_i"]] = r
    batches = [b for b in batches if any(recs[i] is None for i in b)]
part, t0, done = open(pp, "a", encoding="utf-8"), time.time(), sum(r is not None for r in recs)
with torch.inference_mode():
    for b in batches:
        x = torch.tensor([ids[i] for i in b], device="cuda"); L = x.shape[1]
        g = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=64, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=pad, eos_token_id=stop)
        ans = [row[:next((j for j, t in enumerate(row) if t in stop), len(row))] for row in g[:, L:].tolist()]; m = max(1, max(map(len, ans)))
        seq = torch.full((len(b), L + m), pad, device="cuda"); mask = torch.zeros_like(seq); seq[:, :L] = x; mask[:, :L] = 1
        for j, r in enumerate(ans):
            if r: seq[j, L:L + len(r)] = torch.tensor(r, device="cuda"); mask[j, L:L + len(r)] = 1
        hs = torch.stack(model(input_ids=seq, attention_mask=mask, output_hidden_states=True, use_cache=False, logits_to_keep=1).hidden_states)
        lp = torch.log_softmax(hs[-1][:, L - 1:].float() @ W, -1); ent = torch.stack([-(z.exp() * z).sum(-1) for z in lp]); top2 = lp.topk(2, -1).values.exp()
        if H is None: H = np.lib.format.open_memmap(hp, mode="w+", shape=(len(qs), 1 + NS + NO, hs.shape[0], hs.shape[-1]), dtype=np.float16)
        for j, i in enumerate(b):
            n = len(ans[j]); text, key, kind = spans(ans[j]); rg = random.Random(i)
            S = [k for k in range(n) if kind[k] == "span"]; O = [k for k in range(n) if kind[k] == "other"]
            if len(S) > NS: S = [S[0]] + sorted(rg.sample(S[1:-1], NS - 2)) + [S[-1]]
            O = sorted(rg.sample(O, min(NO, len(O)))); slots = S + [-1] * (NS - len(S)) + O + [-1] * (NO - len(O))
            H[i, 0] = hs[:, j, L - 1].float().cpu().numpy()
            for s, k in enumerate(slots):
                if k >= 0: H[i, s + 1] = hs[:, j, L + k].float().cpu().numpy()
            recs[i] = dict(qs[i], _i=i, text=text, answer=key or "", tokens=[tok.decode([t]) for t in ans[j]], kind=kind, slots=slots, n_tokens=n,
                           logprobs=[round(v, 5) for v in lp[j, torch.arange(n, device="cuda"), torch.tensor(ans[j], device="cuda", dtype=torch.long)].tolist()] if n else [],
                           entropies=[round(v, 5) for v in ent[j, :max(n, 1)].tolist()], margins=[round(v, 5) for v in (top2[j, :max(n, 1), 0] - top2[j, :max(n, 1), 1]).tolist()])
        H.flush(); part.writelines(json.dumps(recs[i], ensure_ascii=False) + "\n" for i in b); part.flush(); del hs, lp, g
        if torch.cuda.memory_reserved() > 12e9: torch.cuda.empty_cache()
        done += len(b); print(f"{done}/{len(qs)}  {time.time()-t0:.0f}s", flush=True)
bad = sum(not np.isfinite(H[i]).all() for i in range(len(H))); write_jsonl(OUT / f"answers_{a.tag}.jsonl", recs)
print("FINISHED bad rows", bad, "| no key answer marked:", sum(not r["answer"] for r in recs), "| hidden", H.shape, f"{H.nbytes/1e9:.1f} GB")
