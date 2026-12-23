"""Ask one question and see the risk. Usage: python ask.py "Who created the Python package httpx?" [--rescue]"""
import argparse, sys
sys.stdout.reconfigure(encoding="utf-8")
p = argparse.ArgumentParser(); p.add_argument("question"); p.add_argument("--rescue", action="store_true", help="look the answer up online when the risk is high"); a = p.parse_args()
from engine import Engine
level = lambda r: "HIGH" if r >= .7 else "medium" if r >= .4 else "low"
E = Engine(); words = []
for e in E.ask(a.question):
    if e["type"] == "pre": print(f"Before the first word: {level(e['risk'])} risk ({e['risk']:.2f})", flush=True)
    elif e["type"] == "token": words.append(e)
    else: claim = e
print("Answer:", claim["text"])
print("Shaky pieces:", ", ".join(f"{w['text'].strip()} ({w['risk']:.2f})" for w in words if w["risk"] >= .7 and w["text"].strip(" *\n")) or "none")
if claim["risk"] is None: print("Key answer: not marked by the model, so there is no final score")
else: print(f"Key answer: {claim['answer']} -> {level(claim['risk'])} risk ({claim['risk']:.2f}){'  RED' if claim['red'] else ''}")
if a.rescue and (claim["red"] or claim["risk"] is None):
    r = E.rescuer.rescue([a.question])[0]
    print("Look-up:", f"{r['answer']} (source found: {r['source']['url']})" if r["status"] == "verified" else f"not verified ({r['reason']})")
