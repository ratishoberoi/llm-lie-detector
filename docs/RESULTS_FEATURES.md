# Results for the three features, 23 Dec 2026
Rules: TEST_RULES_FEATURES.md. Model: Qwen3.5-4B. Correct/wrong labels are automatic and have not been checked by a person.

## Shaky words: partly passed
Version 2 was designed after version 1 failed and reuses the same test questions, so treat the scores as slightly optimistic.

| Test | Best entropy/probability signal | Ours | Gain (95% CI) | Rule: gain >= 0.02 | Correct answers shown red (rule: about 10%) |
|---|---|---|---|---|---|
| Fresh questions | .874 | .910 | +.037 (.028 to .046) | pass | 9.2% |
| NQ, unseen | .845 | .873 | +.028 (.020 to .036) | pass | 13.4% |
| Mintaka, unseen | .840 | .870 | +.030 (.022 to .039) | pass | 7.3% |
| PopQA, unseen | .908 | .920 | +.012 (.007 to .017) | FAIL | 8.7% |

Riskiest word is inside the wrong claim: 98 to 99% (rule 80%, pass; measured on version 1 word scores, which are still used for colouring).
Other words red: under 1% (pass, version 1 threshold).

## Brain scan: passed on familiar question types only
Layers 6 to 32 have calibration error of 0.05 or less on fresh questions; layers 1 to 5 fail and are hidden. On unseen datasets many layers fail, so show low/medium/high, never an exact percentage.

## Rescue: passed
| Test | Before | After | Fixed | Broken |
|---|---|---|---|---|
| 200 general questions, 98 searched | 33.0% | 44.0% (+11.0, 95% CI 7.0 to 15.5) | 22 | 0 |
| 42 tech questions, all searched | 29 correct | 38 correct | 9 | 0 |

- 3 of 3 invented packages: "not verified".
- An answer with a source is not always right: 24 of 37 sourced answers matched the label in the general test, 9 were wrong, 4 unclear. Say "source found", not "verified".
- No source found for 61 of 98 searches.
- The tech questions were written by us and are few. 13 had a source error during the run.
- Wikipedia rate limits are a real problem for a public launch.

## Live engine: passed
37 of 40 answers identical to the offline run, mean risk difference 0.002, warning in about 0.15 s. Rescue took 3 to 16 s in three live tries.
