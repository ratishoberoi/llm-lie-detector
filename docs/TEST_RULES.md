# Test rules, fixed before any 20k result was seen (22 Dec 2026)

- Label 1 = wrong. "Unclear" and refusals are left out, never guessed.
- **Fresh test:** 20% of the NQ, PopQA and Mintaka questions that were NOT in the 5,000 pilot. Pilot questions are used only for training.
- **Unseen dataset:** train on the other datasets, test on all non-pilot questions of the left-out one (NQ, PopQA, Mintaka).
  SimpleQA is also reported, but its 1,000 questions were already seen in the pilot, so it does not count as confirmation.
- Layer, position and regularisation are chosen on validation data only: layers 8 to 32 in steps of 2, L2 in {0.1, 1, 10}.
- **Primary comparison:** pre-answer "probe + baselines" minus first-token entropy, AUROC.
  **Pass** = gain of at least 0.02 with the 95% interval above zero, on the fresh test and on each of the 3 unseen datasets.
- Secondary: the same for answers already written, gain over the fused baselines, recall at 10% false alarms, the half where entropy is low.
- **Percentage display:** Platt scaling fitted on validation data. Pass = expected calibration error of at most 0.05 for each dataset in the fresh test.
  The unseen-dataset calibration error is reported too.
- Control: shuffled labels should give about 0.5.

Change made before any 20k result was seen: the Wikidata query service was down, so 4,000 Mintaka questions (CC BY 4.0) replace the planned Wikidata set.
