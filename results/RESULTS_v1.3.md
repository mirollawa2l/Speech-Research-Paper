# Current results (scoring rule v1.3, 2026-12-20)

**Use these numbers.** Reports dated before this page use rule v1.2 and are kept for the record.

**What changed:** the scorer now puts a space between touching Arabic and Latin letters, so a model that writes `الhobbies` gets credit for hearing *hobbies*. It applies to all models. References, term list and context lists are unchanged (checked on all 4,746 train and dev transcripts). No model was rerun. No finding changes direction.

**Settings decided 2026-12-20:** rule v1.3; main hotword weight 10, with weight 4 reported next to it.

**Provisional:** Sirocco results hold only if it was not trained on ArzEn (authors asked, answer pending). Dev data only; the test split is locked. CIs: 1,000 bootstrap draws over 13 recordings.

## E0-E3, Sirocco CTC (492 utterances, 330 term occurrences)

| Condition | WER [95% CI] | Term recall [95% CI] | Term precision | False insertions |
|---|---|---|---|---|
| E0, no list | 22.2 [20.0, 24.4] | 61.2 [53.9, 67.4] | 92.2 | 17 |
| E1, full list, weight 10 | 21.4 [19.5, 23.5] | 89.1 [84.3, 92.4] | 86.0 | 48 |
| E1, full list, weight 4 | 21.4 [19.5, 23.5] | 83.6 [76.1, 88.7] | 90.5 | 29 |
| E2, only the spoken terms, weight 10 | 21.1 [19.2, 23.2] | 90.6 [86.4, 93.8] | 93.4 | 21 |
| E2, only the spoken terms, weight 4 | 21.3 [19.4, 23.4] | 84.8 [77.5, 90.3] | 94.6 | 16 |
| E3, irrelevant terms, weight 10 | 22.2 [20.0, 24.4] | 61.2 [53.9, 67.4] | 92.2 | 17 |
| E3, irrelevant terms, weight 4 | 22.2 [20.0, 24.4] | 61.2 [53.9, 67.4] | 92.2 | 17 |

E2 vs E0 at weight 10: recall +29.4 points [25.5, 33.8], WER -1.0 [-1.3, -0.8]. E1 vs E2 at weight 10: recall -1.5 [-2.9, -0.3], precision -7.5 [-10.3, -4.3].

## E0-E3, Whisper large-v3 prompting (same utterances)

| Condition | WER [95% CI] | Term recall [95% CI] | Term precision | False insertions |
|---|---|---|---|---|
| E0, no list | 66.4 [57.6, 75.2] | 20.6 [14.0, 28.8] | 98.5 | 1 |
| E1, full list (98 terms fit) | 62.3 [54.9, 70.3] | 43.3 [37.3, 48.3] | 54.4 | 120 |
| E2, only the spoken terms | 63.9 [55.6, 72.5] | 24.6 [17.4, 33.2] | 98.8 | 1 |
| E3, irrelevant terms | 62.5 [56.2, 69.3] | 20.6 [13.7, 28.8] | 98.5 | 1 |

## E0-E1 on the full dev set, Sirocco (1,402 utterances)

| Condition | WER [95% CI] | Term recall [95% CI] | Term precision | False insertions |
|---|---|---|---|---|
| E0, no list | 21.6 [20.1, 23.1] | 61.2 [53.9, 67.4] | 90.6 | 21 |
| E1, full list, weight 10 | 21.4 [20.0, 22.8] | 89.1 [84.3, 92.4] | 78.6 | 80 |
| E1, full list, weight 4 | 21.3 [19.8, 22.7] | 83.6 [76.1, 88.7] | 85.2 | 48 |

E1 vs E0: WER -0.23 [-0.43, -0.03] at weight 10 and -0.34 [-0.47, -0.20] at weight 4. The WER effect is small; term recall is the main result.

## E5: hotword weight, Sirocco

| Weight | E1 recall | E1 FI | E1 WER | E2 recall | E2 FI | E2 WER |
|---|---|---|---|---|---|---|
| 2 | 75.8 | 21 | 21.6 | 76.7 | 15 | 21.6 |
| 4 | 83.6 | 29 | 21.4 | 84.8 | 16 | 21.3 |
| 6 | 86.7 | 38 | 21.4 | 88.2 | 15 | 21.2 |
| 8 | 88.5 | 42 | 21.4 | 90.0 | 17 | 21.1 |
| 10 | 89.1 | 48 | 21.4 | 90.6 | 21 | 21.1 |
| 15 | 90.0 | 48 | 21.2 | 91.5 | 21 | 21.1 |
| 20 | 90.0 | 47 | 21.3 | 91.5 | 17 | 21.1 |
| 30 | 89.4 | 47 | 21.9 | 91.2 | 17 | 21.1 |
| 40 | 87.3 | 46 | 22.1 | 90.3 | 16 | 21.1 |

## E4: list size with the spoken terms always listed, Sirocco

| List size | recall, weight 10 | FI, weight 10 | recall, weight 4 | FI, weight 4 |
|---|---|---|---|---|
| 4 | 90.6 | 21 | 84.8 | 16 |
| 16 | 90.6 | 21 | 84.8 | 16 |
| 64 | 90.6 | 23 | 84.8 | 16 |
| 128 | 90.6 | 28 | 84.8 | 18 |
| 256 | 90.3 | 33 | 84.5 | 22 |
| 500 | 90.0 | 43 | 84.2 | 26 |

500 vs 4 terms at weight 10: recall -0.6 [-1.3, 0.0], precision -6.1 [-8.8, -3.1], +2.3 [1.1, 3.3] false insertions per 1,000 words.

## E4: relevance (recall / false insertions; Sirocco at weight 10)

| List size | Sirocco 0% | 25% | 100% | Whisper 0% | 25% | 100% |
|---|---|---|---|---|---|---|
| 4 | 61.2 / 17 | 85.2 / 25 | 90.6 / 21 | 26.7 / 2 | 33.9 / 0 | 36.4 / 4 |
| 8 | 61.2 / 17 | 89.4 / 22 | 90.6 / 21 | 26.7 / 4 | 37.3 / 3 | 38.2 / 7 |
| 16 | 61.2 / 17 | 90.6 / 21 | - | 29.7 / 2 | - | - |
| 32 | 60.9 / 18 | 90.6 / 21 | - | - | - | - |
| 64 | 60.9 / 20 | - | - | - | - | - |

## What we can say

1. Listing the spoken terms raises Sirocco's term recall from 61 to 91%.
2. Lists without the spoken terms do not help CTC at any size or weight. They raise Whisper's recall somewhat, probably by pushing it towards Latin script.
3. Bigger lists add false insertions, not recall.
4. A higher weight raises recall up to about 10, and raises false insertions with the full list.

## Files

All 80 scored outputs and 34 paired comparisons: `rescored_v1.3/scores.csv`, `rescored_v1.3/paired.csv` (made by `evaluation/rescore_all.py`). Omnilingual and MMS were ruled out and not rescored.
The old rule is still available as `ARZEN_V1_2` in `evaluation/normalize.py`.
