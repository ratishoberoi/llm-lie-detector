# Test rules for the three demo features, fixed before any result (23 Dec 2026)

Data: 20,000 full-sentence answers. The model marks its key answer; that marked part is the "claim".
Fresh test = 20% of labelled non-pilot NQ, PopQA and Mintaka questions. Unseen = one of those datasets left out of training.

**1. Shaky words** (choices made on validation data only)
- Claim score = highest word risk inside the claim. Pass = AUROC (wrong vs right claim) at least 0.02 above the best entropy/probability signal,
  95% interval above zero, on the fresh test and all three unseen datasets.
- Right place: in wrong answers, the riskiest word is inside the claim at least 80% of the time (measured on the saved words, up to 8 per answer).
- Few false reds: with the red line set so 10% of correct claims turn red, at most 10% of the other words turn red.

**2. Brain scan**
- One separately calibrated probe per layer. A layer is shown only if its calibration error on the fresh test is at most 0.05.
- Caption: "where the risk signal can be read". No claim about where doubt starts.

**3. Rescue**
- On held-out general questions: net accuracy gain of at least 5 points, at least 3 answers fixed for each one broken,
  and fewer searches than always searching.
- A separate tech question set is reported on its own. Answers without a supporting source must end as "not verified".

Notes added 23 Dec 2026, 16:30, before the final rescue test:
- Shaky words version 1 failed its AUROC rule. Version 2 (separate claim head plus pre-answer risk) was designed after seeing that, so its test is not fully independent.
- The first 40 tech questions were used to fix the rescue engine. The final tech score comes from 45 new questions in tech_heldout.json, run once.
- General rescue test: 200 random questions from the fresh test. Search is triggered when claim risk is above the red line set on validation data. If nothing is verified, the original answer stays and is labelled "not verified".
- 16:50: the general test was stopped after 40 of 200 because Wikipedia rate limits (429) hit 31 of them. Only the waiting and retry code changed (plus: only answers above the red line are searched, as the rule already said). The same 200 questions are run again from the start. The 45 tech questions were NOT rerun: 13 of them had a source error, so that score is a lower bound for coverage.
