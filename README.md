<div align="center">

# LLM Lie Detector

**Watch a language model make something up, layer by layer, while it is still writing.**

[![Model on Hugging Face](https://img.shields.io/badge/Hugging%20Face-probe%20weights-ffcc4d)](https://huggingface.co/oberoi12/llm-lie-detector)
[![Base model](https://img.shields.io/badge/base%20model-Qwen3.5--4B-6f5bd6)](https://huggingface.co/Qwen/Qwen3.5-4B)
[![Licence](https://img.shields.io/badge/licence-Apache%202.0-2f9e6e)](LICENSE)

<img src="assets/scan.svg" alt="Two real layer scans. The right answer, Paris, stays dark in every layer. The made-up name, Ian Grunert, glows in almost every layer." width="100%">

</div>

Language models sound just as sure when they are wrong. But their hidden states often look different. This project trains a small probe (0.7 MB) to read those hidden states in **Qwen3.5-4B** and turn them into a live risk score.

## What it does

| | |
|---|---|
| **Warns you early** | Gives a risk score before the first word is written, in about 0.15 seconds on an RTX 5090. |
| **Marks the shaky words** | Scores every word piece, so you see which part of the sentence to doubt. |
| **Scans the layers** | Shows where in the network the risk signal can be read, from layer 6 to 32. |
| **Looks it up** | When the risk is high, it searches public sources and answers only from what it finds. |

"Lie" is shorthand. The probe finds signs that an answer is likely wrong. It does not show intent.

## Try it

You need an NVIDIA GPU with roughly 10 to 12 GB of free memory. We have only tested an RTX 5090. Install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) first, because plain `pip` on Windows gives you the CPU build.

```bash
git clone https://github.com/ratishoberoi/llm-lie-detector
cd llm-lie-detector
pip install -r requirements.txt
python ask.py "Who created the Python package httpx?" --rescue
```

```text
Before the first word: medium risk (0.53)
Answer: The Python package httpx was created by Ian Grunert.
Shaky pieces: Ian (0.95), Gr (0.97), un (0.98), ert (0.92)
Key answer: Ian Grunert -> HIGH risk (0.97)  RED
Look-up: Tom Christie (source found: https://pypi.org/project/httpx/)
```

The first run downloads Qwen3.5-4B. With `--rescue`, high-risk questions are sent to the public sites listed below. Without it, nothing leaves your computer after the download.

<details>
<summary><b>Use it from Python</b></summary>

```python
from engine import Engine

engine = Engine()
for event in engine.ask("Who created the Python package httpx?"):
    if event["type"] == "pre":       # before the first word
        print("early risk", event["risk"])
    elif event["type"] == "token":   # one per word piece
        print(event["text"], event["risk"], event["scan"])
    else:                            # the final verdict on the key answer
        print(event["answer"], event["risk"], event["red"])
```

</details>

## How it works

```mermaid
flowchart TD
    Q["Your question"] --> M["Qwen3.5-4B<br/>32 layers"]
    M -->|"before word 1"| E["Early warning"]
    M -->|"each word"| W["Word risk +<br/>layer scan"]
    E --> C["Final risk of<br/>the key answer"]
    W --> C
    C -->|"low"| K["Keep the answer"]
    C -->|"high"| R["Look it up"]
```

Each probe is a logistic regression on one layer's hidden state. The final score combines three of these probes with ordinary uncertainty signals such as entropy and word probability.

**When the risk is high**, the model plans where to look, and its new answer counts only if the text it points to really is in the source.

```mermaid
flowchart TD
    A["High-risk answer"] --> B{"What kind of<br/>question is it?"}
    B -->|"general"| W["Wikipedia"]
    B -->|"code or web"| S["Stack Overflow, MDN"]
    B -->|"package or project"| P["PyPI, npm, GitHub"]
    B -->|"paper"| X["arXiv, Crossref"]
    B -->|"version dates"| V["endoflife.date"]
    W & S & P & X & V --> F{"Is the answer<br/>in the source?"}
    F -->|"yes"| Y["New answer + link"]
    F -->|"no"| N["Marked 'not verified'"]
```

## Results

How well it tells wrong answers from right ones, as AUROC (0.5 is a coin flip, 1.0 is perfect). "Unseen" means that whole dataset was left out of training. Our target was a gain of at least 0.02 over the best entropy or probability signal.

| Test | Best simple signal | This probe | Gain (95% CI) | Target |
|---|:-:|:-:|:-:|:-:|
| Fresh questions | .874 | **.910** | +.037 (.028 to .046) | met |
| Natural Questions, unseen | .845 | **.873** | +.028 (.020 to .036) | met |
| Mintaka, unseen | .840 | **.870** | +.030 (.022 to .039) | met |
| PopQA, unseen | .908 | **.920** | +.012 (.007 to .017) | missed |

On fresh questions, **73% of wrong answers turn red, and so do 9% of right ones**.

| Look-up test | Before | After | Fixed | Broken |
|---|:-:|:-:|:-:|:-:|
| 200 general questions | 33.0% | **44.0%** | 22 | 0 |
| 42 tech questions we wrote | 29 right | **38 right** | 9 | 0 |

The targets were written down before the first tests ([features](docs/TEST_RULES_FEATURES.md), [early warning](docs/TEST_RULES.md)), and later changes are noted there. The [full results](docs/RESULTS_FEATURES.md) include what failed.

## Limits

- **One model only.** It works with this exact version of Qwen3.5-4B. It cannot look inside ChatGPT, Claude or any other model.
- **Short factual questions in English.** Long answers, opinions, maths, code and other languages are untested.
- **Labels were made automatically** and have not been checked by a person.
- **Scores may be slightly optimistic.** The final score is a second version, designed after the first missed its target, and it was tested on the same questions.
- **Read the risk as low, medium or high.** On unfamiliar kinds of question, the exact numbers are not well calibrated.
- **"Source found" does not mean "true".** Of 37 sourced answers in the general test, 24 were right, 9 wrong and 4 unclear.
- Do not use it for medical, legal, financial or safety decisions.

## What is in here

```text
ask.py            ask one question from the terminal
engine.py         the model and the probes, live
rescue.py         the look-up
sources.py        the public sources it can search
probes/           trained probe weights
docs/             test rules and full results
research/         the scripts that made the data, trained and tested everything
```

<details>
<summary><b>Training it yourself</b></summary>

```mermaid
flowchart LR
    A["20,000 questions"] --> B["Qwen answers<br/>and we save its<br/>hidden states"] --> C["Label right<br/>or wrong"] --> D["Train on<br/>14,712 answers"] --> E["Test on 2,573<br/>fresh answers"]
```

This is not one command. Run the numbered scripts in `research/` from the main folder with `PYTHONPATH=.` set. Script `1c` needs Mintaka's training file saved as `data/mintaka_train.json`, `data/questions_all.jsonl` is the output of `1b` and `1c` joined, and the saved hidden states take tens of GB. Copy the two new `demo_*.npz` files from `out/` to `probes/` when you are done.

</details>

## Next

- [ ] A live demo in the browser
- [ ] More models
- [ ] Hindi and other languages
- [ ] Right/wrong labels checked by people

Found an answer it gets badly wrong? [Open an issue](https://github.com/ratishoberoi/llm-lie-detector/issues) with the question and the output. Those are the most useful reports. If you find the project useful, a star helps others find it.

## Credits

Built by [Ratish Oberoi](https://github.com/ratishoberoi). Base model: [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache 2.0). Questions came from Natural Questions (NQ-Open), PopQA, Mintaka and SimpleQA Verified. The datasets are not included here. Code and probe weights are under [Apache 2.0](LICENSE).
