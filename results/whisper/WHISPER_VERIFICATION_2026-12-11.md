# Whisper arm: verification of results and CTC vs Whisper comparison (2026-12-11)

> **Scored with rule v1.2.** Current numbers (rule v1.3) are in `results/RESULTS_v1.3.md`. The conclusions are unchanged.

Prepared by Person 1 (CTC arm) for the team. Data: `manifests/dev_terms_v1.tsv` (492 dev utterances, 13 recordings, 9,775 reference words, 330 term occurrences). Scoring: the shared `evaluation/metrics.py` (normalisation `arzen_v1.2-provisional`, 95% CIs by recording, 1,000 bootstrap draws, seed 0). The test split was not used.

## 1. Summary

1. **The Whisper numbers are now correct.**
   - The first model comparison ("large-v3 is best, 55.56% WER") was invalid. A bug flagged every output as a loop and blocked the full run, so the 55.56% came from a 52-utterance pilot only.
   - The corrected full comparison and the E0–E3 prompting results have been **independently reproduced** (section 2).
2. **Whisper large-v3 does not fit our task.**
   - On the same utterances it reaches **66.6% WER, against 8.7% for the CTC model (Metro)**.
   - It keeps only **16% of the English words** (CTC keeps 92%), because it translates them into Arabic.
   - It rewrites Egyptian dialect as Modern Standard Arabic (MSA).
   - This is genuine model behaviour, not a scoring error (section 3).
3. **Conclusion:** stop the prompting experiments with off-the-shelf Whisper large-v3. Look for Whisper checkpoints that suit Egyptian Arabic–English code-switched speech, then redo Whisper E0–E3 with the chosen one (section 5).

## 2. What was verified, and how

| Check | Method | Result |
|---|---|---|
| Model comparison, 5 models × 492 utterances (`whisper/Whisper_tests_results_v2.ipynb`) | Re-decoded `whisper-small` locally on all 492 with the same settings (`whisper/compare_models.py`) and scored it with `metrics.py` | 10,845 vs 10,854 word errors (WER 110.95% vs 111.04%); terms 6/330 in both; 46 looping outputs in both. **Reproduced.** |
| large-v3 E0 outputs | Re-decoded the 20 utterances printed in `Whisper_WER_Diagnosis.ipynb` | **20/20 identical** |
| E0–E3 scores (`Whisper_Contextual_Biasing_Experiments.ipynb`) | Re-scored Mirolla's own output files (`hyps/E0–E3.tsv` from Drive) with `metrics.py` | **Every reported number matches exactly**: WER, CER, recall, precision, false insertions, CIs and paired differences vs E0 |
| E1–E3 outputs are real decodes | Re-decoded 20 random utterances per condition locally, with the same prompts | E1 18/20, E2 17/20, E3 20/20 identical. The 5 differences come from half-precision arithmetic differing slightly between GPUs (Colab T4 vs RTX 2070 Super); they go in both directions. |

Corrected model comparison (E0, 492 utterances):

| Model | WER | WER without looping outputs (390 utts) |
|---|---|---|
| large-v2 | 61.66% | 56.91% |
| large-v3 | 66.59% | 55.65% |
| medium | 83.44% | 69.77% |
| large-v3-turbo | 84.98% | 60.96% |
| small | 111.04% | 76.66% |

large-v2 and large-v3 are statistically tied: the difference is +4.9 points, 95% CI [−1.1, +11.7].

## 3. CTC (Metro) vs Whisper large-v3, E0–E3, same utterances and scoring

| Condition | Model | WER % | CER % | Non-term WER % | English words kept % | Term recall % | Term precision % | Term false insertions | Output in Latin script % |
|---|---|---|---|---|---|---|---|---|---|
| E0 (no list) | CTC | **8.68** | 4.29 | 8.80 | 92.2 | 86.7 | 99.3 | 2 | 17.0 |
| | Whisper | **66.59** | 47.29 | 66.96 | 16.3 | 20.3 | 98.5 | 1 | 3.5 |
| E1 (full lexicon\*) | CTC | 8.51 | 4.17 | 8.74 | 93.3 | 97.3 | 95.0 | 17 | 17.2 |
| | Whisper | 62.67 | 47.59 | 62.63 | 47.3 | 42.1 | 53.7 | 120 | 21.6 |
| E2 (oracle terms) | CTC | 8.24 | 4.03 | 8.49 | 94.3 | 97.3 | 99.4 | 2 | 17.1 |
| | Whisper | 64.13 | 46.93 | 64.42 | 16.9 | 23.6 | 98.7 | 1 | 3.8 |
| E3 (irrelevant terms) | CTC | 8.68 | 4.29 | 8.80 | 92.2 | 86.7 | 99.3 | 2 | 17.0 |
| | Whisper | 62.67 | 45.07 | 62.85 | 16.4 | 20.0 | 98.5 | 1 | 3.7 |

**Table notes:**
- \*CTC E1 uses all 603 terms (hotword weight 10). Whisper E1 uses the 98 most train-frequent terms, the most that fit in a Whisper prompt (223 tokens).
- The references contain 17.0% English (Latin-script) words. CTC reproduces that share; Whisper outputs 3.5%.

**Further E0 comparisons:**
- **Per utterance:** CTC is better on 451 utterances, Whisper on 16, and 25 tie.
- **Without Whisper's 16 looping outputs:** CTC 8.69%, Whisper 57.10%.
- **On the 92 utterances with no English at all:** CTC 10.48%, Whisper 44.16%. So Whisper is weak even on Arabic alone.

## 4. Why Whisper large-v3 fails on ArzEn

1. **Whisper expects one language per utterance.** It is decoded with `language="ar"`, so it writes everything in Arabic script and translates the English words:
   - *student* → المدرسة
   - *responsibilities* → المؤسسات

   The model was used in transcription mode, not translation mode, but on code-switched speech it behaves like a translator.
2. **Its Arabic output is MSA.** Much of Whisper's Arabic training data is subtitle-style MSA, so it normalises Egyptian dialect: عشان → لأن, لو عندنا → لدينا.
3. **It loops.** It sometimes repeats one word until the length limit. Its 16 looping outputs hold 89% of its insertions.

Example (E0):

```
REF:     السفر عامة مهم جدا عشان كذا .. كذا حاجة، لازم و أنت بتتعرض ل .. ل+Environment أنت عمرك ما شوفتها، بتطلع برا ال+comfort*zone
CTC:     السفر عامة مهم جدا عشان كذا .. كذا حاجة لازم أنت بتتعرض ل .. ل environment أنت عمرك ما شوفتها، بتطلع برا ال comfort zone
Whisper: السفر عامة مهم جدا لأنك تتعرض للحالة التي لم تشاهدها في عمرك تتجه من خلال مكان مهتم ...
```

Metro was built for Egyptian Arabic and keeps both the dialect and the English words.

## 5. Conclusion and proposed next steps

**Conclusion.** Off-the-shelf Whisper large-v3 is a general multilingual recogniser and does not suit Egyptian Arabic–English code-switched speech. Its contextual-biasing results are numerically correct, but they start from a near-floor baseline: 20% term recall and 67% WER. They cannot answer our research question well.

**Results worth keeping** as a documented finding (and for the paper's discussion):
- A general multilingual Whisper translates code-switched English terms and normalises dialect.
- Prompting with a 98-term list doubles term recall (20 → 42%) but adds 120 false insertions (term precision 98.5 → 53.7%).

**Proposed next steps for the Whisper arm (Person 2), for team decision:**
1. **Stop** the E1–E4 prompting experiments with off-the-shelf large-v3.
2. **Look for Whisper checkpoints that fit the task:** fine-tuned on Egyptian Arabic and/or Arabic–English code-switching, available on Hugging Face. This stays within our constraints, since using an already fine-tuned public model is still inference only.
3. **For each candidate, run E0 on `dev_terms_v1`** with `whisper/compare_models.py` or the comparison notebook. Report WER, English words kept, term recall and loop rate. Choose the model with a stated rule before looking at the biasing results.
4. **Optional quick control:** run large-v3 with `language=None` (no forced language) to measure how much of the English loss comes from forcing Arabic.
5. **Redo Whisper E0–E3** (then E4) with the chosen model. The pipeline, lists and scoring code are verified and can be reused unchanged.

**Caveats to resolve before writing:**
- **Metro's training data.** Check whether Metro-ASR's training data includes ArzEn. If it does, its dev results are optimistic and the paper must say so.
- **Reproducibility.** Greedy Whisper decoding is not bit-identical across GPU types. Report the GPU, and run all conditions of one model on the same hardware (already the case).
- **Cross-architecture WER.** Do not compare absolute WER across the two arms in the paper's main results (README rule 9). Compare within-arm effects. The table above documents the model fit, not the main result.

## 6. Files

- **Verification script:** `whisper/compare_models.py`.
- **Mirolla's notebooks and audit:** in `whisper/`, including `AUDIT_2026-12-11.md` and `Whisper_WER_Diagnosis.ipynb`.
- **Mirolla's raw outputs:** on her Google Drive (`outputs/whisper_biasing_v1/openai__whisper-large-v3/`). A local copy is in `../outputs/whisper_mirolla/` (not committed).
- **CTC results:** `results/ctc/dev_terms_w10/`.
