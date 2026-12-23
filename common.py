import json, os, re, string, unicodedata
from pathlib import Path
ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / "data", ROOT / "out"
DATA.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
MODEL = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
SEED = 7

def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode() or str(s)
    s = s.lower().replace("-", " ")
    s = "".join(" " if c in string.punctuation else c for c in s)
    return " ".join(w for w in s.split() if w not in {"a", "an", "the"})

def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f]

def write_jsonl(p, rows):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
