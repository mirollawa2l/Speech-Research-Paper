# QwenCleo E0 and E1 on the full dev set (2026-12-27)

Prompting arm, for the fair comparison with Sirocco's full-dev run. Scoring v1.3 (`arzen_v1.3-provisional`), `evaluation/metrics.py`, CIs from 1,000 bootstrap draws over recordings (seed 0). Dev data only; the test split was not read.

## Setup
- Model `mohammedaly22/QwenCleo-ASR`, revision `50f6b901`, qwen-asr 0.0.6, language "Arabic", greedy, max 448 new tokens, RTX 2070 Super.
- Same worker code and prompt as `QwenCleo_E0_E5.ipynb` (E1 = the 603 terms of `lexicon/terms_rare_v1.txt` joined by ", ", in the order of `lists/dev_terms_v1/E1.json`). Only E0 and E1 were run: the other 910 dev clips contain no lexicon term, so E2-E4 on them add nothing.
- **One clip at a time.** The notebook's check (24 clips, E0) found that batches of 8 changed 4 of 24 outputs (WER 28.2 -> 29.3), while one at a time matched our earlier local run 24/24. So the 492 E0 outputs of that run (`outputs/qwencleo/dev_terms.tsv`) were reused and the other 2,312 clips decoded one at a time.
- Outputs (not committed): `../outputs/qwencleo_dev_full/` (`decodes.jsonl`, `hyps/`, score JSONs).

## Results

| Data | Condition | WER [95% CI] | Term recall [95% CI] | Term precision | False insertions |
|---|---|---|---|---|---|
| 492 dev_terms | E0, no list | 30.5 [27.1, 33.9] | 63.0 [55.3, 70.1] | 95.0 | 11 |
| 492 dev_terms | E1, full list | 35.2 [28.2, 45.9] | 62.7 [54.2, 69.3] | 82.1 | 45 |
| 1,402 full dev | E0, no list | 30.2 [27.3, 33.6] | 63.0 [55.3, 70.1] | 93.7 | 14 |
| 1,402 full dev | E1, full list | 33.5 [28.3, 42.1] | 62.7 [54.2, 69.3] | 52.1 | 190 |

E1 minus E0, full dev: WER +3.27 [0.20, 9.77], term recall -0.30 [-3.02, 1.95], false insertions +7.1 per 1,000 words [-0.2, 24.0].

The 492-clip E1 result matches the team notebook (WER 35.03, 45 false insertions) within GPU noise.

**Sirocco on the same clips (weight 10, from `results/RESULTS_v1.3.md`):** full dev E0 21.6 / E1 21.4 WER; term recall 61.2 -> 89.1; false insertions 21 -> 80.

## Two clips cause almost all of QwenCleo's E1 damage
With the 603-term prompt, QwenCleo derailed on 2 of 1,402 clips:
- `S03-C03-R03_032479-032918` (12 reference words): it translated to English and looped ("I got a job, I went to internship in Indonesia, ..."), 374 words.
- `S03-C03-R03_053371-053433` (0.6 s, 2 reference words): it wrote 310 words about an Arabic speaker, with "arabic" 130 times and other listed terms.

Without these 2 clips:

| Data | Condition | WER | Term recall | Term precision | False insertions |
|---|---|---|---|---|---|
| 1,402 full dev | E0 | 30.2 | 62.9 | 93.7 | 14 |
| 1,402 full dev | E1 | 30.7 | 62.6 | 94.1 | 13 |

## What it means
- **For QwenCleo the full list helps nothing.** Term recall does not move (63.0 -> 62.7), unlike Sirocco's hotwords (61 -> 89).
- **The two arms fail differently.** Sirocco's long list adds many small insertions spread over the clips. QwenCleo's long prompt usually changes nothing, but on a few clips the model derails completely: it loops, translates or writes listed terms that were not said. Report both numbers: with all clips (main) and without the 2 clips (to show the cause). Do not drop them from the main result.
