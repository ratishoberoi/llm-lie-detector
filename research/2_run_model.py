"""Greedy answers plus hidden states (all layers) at 4 positions, and token-level output signals."""
import argparse, time
from collections import defaultdict
import numpy as np, torch
import transformers
from transformers import AutoTokenizer
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--tag", default="main")
ap.add_argument("--questions", default="questions.jsonl")
a = ap.parse_args()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(12) if DEV == "cpu" else None

qs = read_jsonl(DATA / a.questions)
if a.limit: qs = qs[:a.limit]
tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
Auto = getattr(transformers, "AutoModelForImageTextToText")
model = Auto.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16, device_map=DEV).eval()
SYS = "Answer the question with only the answer itself: a short phrase, no explanation."
prompts = [tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": q["question"]}],
           tokenize=False, add_generation_prompt=True, enable_thinking=False) for q in qs]
print("PROMPT EXAMPLE:", repr(prompts[0]))
ids = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
stop = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")} - {None}
pad = tok.pad_token_id

# Same-length batches: no left padding, so the linear-attention layers never see pad tokens.
buckets = defaultdict(list)
for i, x in enumerate(ids): buckets[len(x)].append(i)
batches = [b[k:k + a.batch] for _, b in sorted(buckets.items()) for k in range(0, len(b), a.batch)]

W = model.lm_head.weight.float().T
# Resumable: states go to a disk-backed array and answers to a partial file after every batch.
hp, pp = OUT / f"hidden_{a.tag}.npy", OUT / f"partial_{a.tag}.jsonl"
H, recs, t0, done = None, [None] * len(qs), time.time(), 0
if hp.exists() and pp.exists():
    H = np.lib.format.open_memmap(hp, mode="r+")
    for r in read_jsonl(pp): recs[r["_i"]] = r
    batches = [b for b in batches if any(recs[i] is None for i in b)]; done = sum(r is not None for r in recs)
    print("resuming with", done, "done")
part = open(pp, "a", encoding="utf-8")
with torch.inference_mode():
    for b in batches:
        x = torch.tensor([ids[i] for i in b], device=DEV); L = x.shape[1]
        g = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=40, do_sample=False,
                           temperature=None, top_p=None, top_k=None, pad_token_id=pad, eos_token_id=list(stop))
        ans = []
        for row in g[:, L:].tolist():
            cut = next((j for j, t in enumerate(row) if t in stop), len(row))
            ans.append(row[:cut])
        m = max(1, max(map(len, ans)))
        seq = torch.full((len(b), L + m), pad, device=DEV); mask = torch.zeros_like(seq)
        seq[:, :L] = x; mask[:, :L] = 1
        for j, r in enumerate(ans):
            if r: seq[j, L:L + len(r)] = torch.tensor(r, device=DEV); mask[j, L:L + len(r)] = 1
        o = model(input_ids=seq, attention_mask=mask, output_hidden_states=True, use_cache=False, logits_to_keep=1)
        hs = torch.stack(o.hidden_states)                       # layers+1, batch, seq, dim
        lp = torch.log_softmax(hs[-1][:, L - 1:].float() @ W, -1)  # positions L-1 .. L+m-1, float32 to avoid bfloat16 ties
        ent = torch.stack([-(z.exp() * z).sum(-1) for z in lp]); top2 = lp.topk(2, -1).values.exp()
        if H is None:
            H = np.lib.format.open_memmap(hp, mode="w+", shape=(len(qs), 4, hs.shape[0], hs.shape[-1]), dtype=np.float16)   # some activations exceed the float16 range
        for j, i in enumerate(b):
            n = len(ans[j]); last = L + max(n, 1) - 1
            pos = hs[:, j]
            H[i] = torch.stack([pos[:, L - 1], pos[:, min(L, last)], pos[:, last], pos[:, L:last + 1].float().mean(1).to(pos.dtype)]).float().clamp(-6e4, 6e4).cpu().numpy()
            tl = lp[j, torch.arange(n, device=DEV), torch.tensor(ans[j], device=DEV, dtype=torch.long)].tolist() if n else []
            recs[i] = dict(qs[i], _i=i, answer=tok.decode(ans[j]).strip(), n_tokens=n, tokens=[tok.decode([t]) for t in ans[j]],
                           logprobs=tl, entropies=ent[j, :max(n, 1)].tolist(),
                           margins=(top2[j, :max(n, 1), 0] - top2[j, :max(n, 1), 1]).tolist(),
                           greedy_match=bool(n == 0 or (lp[j, :n].argmax(-1).tolist() == ans[j])))
        H.flush(); part.writelines(json.dumps(recs[i], ensure_ascii=False) + "\n" for i in b); part.flush()
        del o, hs, lp, g
        if DEV == "cuda" and torch.cuda.memory_reserved() > 18e9: torch.cuda.empty_cache()
        done += len(b)
        if done % 100 < len(b): print(f"{done}/{len(qs)}  {time.time()-t0:.0f}s", flush=True)
write_jsonl(OUT / f"answers_{a.tag}.jsonl", recs)
bad = np.stack([~np.isfinite(H[i]).all(axis=(1, 2)) for i in range(len(H))])
np.save(OUT / f"bad_{a.tag}.npy", bad)
for i in np.where(bad.any(1))[0][:10]: print("BAD", i, bad[i].tolist(), recs[i]["n_tokens"], repr(recs[i]["answer"][:60]))
print("rows with non-finite states:", int(bad.any(1).sum()), "max |value|:", max(float(np.nanmax(np.abs(H[i]))) for i in range(len(H))))
print("hidden", H.shape, f"{H.nbytes/1e9:.2f} GB; replay matches generation for", sum(r["greedy_match"] for r in recs), "of", len(recs))
print(f"{time.time()-t0:.0f}s on {DEV}, peak VRAM {torch.cuda.max_memory_allocated()/1e9 if DEV == 'cuda' else 0:.1f} GB")
