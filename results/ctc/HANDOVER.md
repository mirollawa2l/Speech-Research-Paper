# CTC arm: handover to Person 4 (Scoring & Writing)

> **Scored with rule v1.2.** Current numbers (rule v1.3) are in `results/RESULTS_v1.3.md`. The conclusions are unchanged.

From Person 1 (CTC), 2026-12-11. Everything here is on the **dev split only**: preliminary, with the test split still locked. Hotword weight is 10, the pyctcdecode default; it was **not tuned**. E4 and E5 have not been run yet.

---

## 1. What you are receiving

| File | What it is | Use it for |
|---|---|---|
| `results/ctc/dev_terms_w10/summary.csv` | E0–E3 for all / term / control groups, plus paired differences vs E0, as one long table (`file, kind, metric, value, ci_low, ci_high, ...`) | Results tables. Values are fractions (0.0868 = 8.68%). FI is per 1,000 words. |
| `results/ctc/dev_terms_w10/term_outcomes.csv` | Every term spoken or output: reference count, and correct / inserted per condition | Error analysis, examples of recovered and inserted terms |
| `results/ctc/E0_greedy_summary.csv` | Greedy E0 on dev200 and dev_terms | Plain baseline (not the comparison baseline, see 3.4) |
| `results/ctc/dev_terms_w10/*.json` | The raw metrics.py outputs the CSVs are built from; `decode_*.json` holds the exact decoder settings | Provenance |
| `results/ctc/*run_info.json` | How the Metro logits were produced (model revision, preprocessing) | Methods |
| `ctc/README.md` | The CTC write-up: setup, results, observations | Methods / Results drafting |

To regenerate the tables after any re-scoring (both are new shared tools in `evaluation/`):

```bash
python evaluation/collect_results.py --glob "results/ctc/dev_terms_w10/E*_*.json" --out results/ctc/dev_terms_w10/summary.csv
python evaluation/term_outcomes.py --refs manifests/dev_terms_v1.tsv --terms lexicon/terms_rare_v1.txt \
    --hyps E0=<E0.tsv> E1=<E1.tsv> E2=<E2.tsv> E3=<E3.tsv> --out <term_outcomes.csv>
```

Both work on Whisper outputs too, so the two arms can share one table format.

---

## 2. Methods facts (CTC arm)

**Data**
- ArzEn Speech Corpus v1.0 (Hamed et al., 2020), CC BY-SA 4.0. Spontaneous Egyptian Arabic–English interviews, 16 kHz mono.
- Splits come from the corpus split files, matched on the full recording ID: train 3,344 / dev 1,402 / test 1,470 utterances.
- Utterance clips are cut from the full recordings with the Kaldi `segments` times.
- Duration filter: 0.5–30 s. This removes 3 dev utterances.

**Normalisation** (`evaluation/normalize.py`, policy `arzen_v1.2-provisional`), applied identically to references and hypotheses:
- NFKC; Arabic-Indic digits → ASCII.
- `[HES]`, `[LAUGHTER]`, `[HUM]` removed.
- `*` and `+` → space. Both are corpus markers inside code-switched words: `ال+bachelor*project` → `ال bachelor project`.
- Diacritics and tatweel removed; alef and ya unified; ta marbuta → ha.
- Latin lowercased; punctuation → space.

Why the two marker rules matter: Metro writes `ال bachelor project`. The old rules (join `+`, delete `*`) inflated Metro's WER: E0 dev200 was 14.8% under the original rules vs 8.8% under v1.2, and the English terms couldn't be matched. Keep this in mind if Whisper writes these differently.

**Term lexicon** (`lexicon/terms_rare_v1.txt`, frozen)
- "Rare English terms": English tokens and annotator-marked `*` compounds from **train transcripts only** with `wordfreq` zipf_en < 4.5 (fewer than about 32 per million words). Transcription tags are excluded.
- 603 terms: 554 single words, 49 multi-word.
- Chosen because truly *technical* terms are rare in ArzEn (interviews about study, work and hobbies). This is the "rare English-origin terms" fallback from the proposal.
- Known quirk: wordfreq's phrase estimate keeps `image processing` but drops `software development`.

**Evaluation set** (`manifests/dev_terms_v1.tsv`): 492 dev utterances, 68.8 min, 9,775 reference words, all 13 dev recordings.
- *term group:* all 246 dev utterances containing a lexicon term. They hold 330 occurrences of 117 distinct terms.
- *control group:* 246 random term-free dev utterances (seed 42).
- The dev references were used only to find these utterances, after the lexicon was frozen.

**Context lists** (`lists/dev_terms_v1/`, identical for both arms)
- E0: no list.
- E1: all 603 terms, for every utterance.
- E2 (oracle): the lexicon terms in the utterance's reference; empty for control utterances.
- E3: the same size as E2, drawn from the lexicon, sharing no word with the reference. Control utterances get a size drawn from the term group's E2 sizes. Seed `42-<utt_id>`.
- List sizes: E2 has 1–3 terms (296 in total); E3 has 1–3 (581 in total).

**Model**
- Metro-ASR Small (`mohammedaly22/Metro-ASR-Small`, revision `7eec4c6`): Conformer-CTC, 61.6M parameters, FP32.
- 5,000-token vocabulary: 4,997 SentencePiece BPE pieces plus blank, unk and pad.
- Metro's own log-Mel front end: 80 Slaney mels, 25 ms window, 10 ms hop, per-utterance mean/variance normalisation. Inference runs one utterance at a time.

**Decoding**
- Metro runs once; per-frame log-probabilities are stored as float16. Greedy decoding from the stored file matches the live model on 492/492 utterances.
- Decoder: pyctcdecode 0.5.0, beam width 100, **no language model**.
- The decoder labels are Metro's subword pieces, keeping the word-start marker `▁`. That lets pyctcdecode merge pieces into words and match whole-word or multi-word hotwords.
- Biasing: pyctcdecode `hotwords` = the utterance's list, `hotword_weight` = 10.
- **E0 = the same beam decoder with no hotwords.** It is the baseline for all comparisons.

**Metrics** (`evaluation/metrics.py`)
- Scope: WER, CER, English-token precision/recall, term precision/recall, term false insertions per 1,000 reference words, list false insertions per 1,000 words, and non-term WER.
- Matching:
  - Terms are matched as whole-token sequences: longest first, no overlap.
  - Bag match per utterance: word order inside an utterance is ignored.
  - Non-term WER is WER after deleting all term occurrences from the reference and the hypothesis.
- Uncertainty:
  - 95% percentile bootstrap, 1,000 resamples, seed 0, **resampling whole recordings** (13 dev recordings).
  - Differences use a **paired** bootstrap.

---

## 3. Results (dev_terms_v1, weight 10)

### 3.1 Main table: all 492 utterances, 95% CI by recording

| Condition | WER % | CER % | non-term WER % | term recall % | term precision % | term FI / 1k (count) |
|---|---|---|---|---|---|---|
| E0 no list | 8.68 [6.89, 10.64] | 4.29 | 8.80 | 86.67 [80.54, 92.88] | 99.31 | 0.20 (2) |
| E1 full lexicon (603) | 8.51 [6.95, 10.25] | 4.17 | 8.74 | 97.27 [94.89, 99.39] | 94.97 [92.49, 97.19] | 1.74 [1.04, 2.45] (17) |
| E2 oracle | 8.24 [6.65, 9.99] | 4.03 | 8.49 | 97.27 [94.89, 99.39] | 99.38 | 0.20 (2) |
| E3 irrelevant | 8.68 [6.89, 10.64] | 4.29 | 8.80 | 86.67 [80.54, 92.88] | 99.31 | 0.20 (2) |

Raw counts: 330 term occurrences in the references. Correct: E0 286, E1 321, E2 321, E3 286. Terms in the output: E0 288, E1 338, E2 323.

### 3.2 Paired differences vs E0: all utterances, 95% CI by recording

**Bold** = the CI excludes 0.

| | WER (pts) | non-term WER (pts) | term recall (pts) | term precision (pts) | term FI / 1k |
|---|---|---|---|---|---|
| E1 − E0 | −0.16 [−0.43, +0.08] | −0.06 [−0.27, +0.13] | **+10.6 [+5.5, +15.4]** | **−4.3 [−6.4, −2.5]** | **+1.53 [+0.92, +2.14]** |
| E2 − E0 | **−0.44 [−0.69, −0.20]** | **−0.32 [−0.50, −0.14]** | **+10.6 [+5.5, +15.4]** | +0.1 [−1.2, +1.3] | 0.00 [−0.39, +0.42] |
| E3 − E0 | 0 | 0 | 0 | 0 | 0 |

E3 produced byte-identical output to E0 on all 492 utterances.

### 3.3 By group (WER %, term FI count)

| | term group (246 utts, 5,698 words) | control group (246 utts, 4,077 words) |
|---|---|---|
| E0 | WER 8.30, FI 2 | WER 9.20, FI 0 |
| E1 | WER 7.86, FI 13 | WER 9.42, FI 4 (0.98 / 1k) |
| E2 | WER 7.55, FI 2 | WER 9.20 (list empty, = E0) |
| E3 | WER 8.30, FI 2 | WER 9.20, FI 0 |

### 3.4 Greedy reference points (no beam search)

| Set | n | WER % | CER % | term recall % |
|---|---|---|---|---|
| dev200 (random, seed 42) | 200 utts / 3,961 words / 45 term occ. | 8.79 [6.62, 11.72] | 4.57 | 84.4 [67.5, 97.4] |
| dev_terms (all) | 492 / 9,775 / 330 | 8.89 [7.12, 10.90] | 4.37 | 85.76 [79.15, 92.07] |

Use E0-beam (3.1), not greedy, as the baseline for E1–E3. Greedy and E0-beam differ only through the decoder (8.89% vs 8.68% WER).

---

## 4. Findings to write up (dev, preliminary)

1. **H1 supported on dev: relevant context helps.**
   - The E2 oracle raises term recall by 10.6 points [5.5, 15.4]. It recovers 35 of the 44 occurrences E0 missed and loses none: internship ×4, robot ×3, venice ×2, image processing, crossfit, …
   - Non-term (mostly Arabic) WER also improves slightly but significantly (−0.32 pts), so biasing did not hurt the surrounding Arabic.
2. **The full lexicon reaches the same recall but costs precision.**
   - E1 matches E2's recall, but term precision drops 4.3 points and false insertions rise from 2 to 17 (1.74 per 1k words).
   - 4 of these are in term-free (control) utterances.
   - The inserted terms are mostly short or sound like real speech: kg ×2, ai ×2, lectures ×2, tas, mic, bye, acted, batman, assign, impress (full list in `term_outcomes.csv`).
   - Overall WER does not change significantly: the recall gains and insertions roughly cancel. This is exactly why WER alone is not enough.
3. **H2 not supported in this form: random irrelevant lists do nothing.**
   - E3 changed 0 of 492 outputs at weight 10, and also at 20.
   - At weight 40 it changed 2 outputs through partial-word bonuses (e.g. `cs two` → `ts two`), still without inserting any listed term.
   - Interpretation: with CTC hotwords, a listed term is only inserted if it *sounds like* what was said. Irrelevance alone is not enough.
   - Suggested wording: "size-matched random distractors did not induce false insertions; insertions under E1 came from acoustically confusable lexicon entries."
4. **Cost:** decoding 492 utterances takes about 7 s on CPU for E0/E2/E3, and about 230 s for E1 (603 hotwords per utterance).

## 5. Caveats to state in the paper

- **Dev only.** The test split is untouched. Weight 10 is untuned (E5 will sweep it).
- **Wide CIs.** The CIs resample 13 recordings, so they are wide and conservative. Utterance-level CIs would be narrower but would overstate certainty.
- **Small numbers.** Only 330 term occurrences (117 distinct terms) and 17 E1 insertions. Report counts next to rates.
- **Oracle.** E2 uses the reference to build lists. It is an upper bound, not a deployable setting.
- **Matching.** Term matching is a bag match per utterance; word position is not checked.
- **Normalisation.** v1.2 is still marked provisional. Any change means re-scoring both arms.
- **Old numbers.** Earlier numbers (`docs/`: 23.3% WER on 20 dev utterances) come from a different sample and the old normalisation. Don't compare them with these.
- **Comparisons.** Compare effects within a model (E2 − E0 for Metro vs E2 − E0 for Whisper), not absolute WER across architectures.

## 6. Still open (CTC)

- **E5:** hotword weight sweep (about 2–40) on dev_terms. This gives the recall vs false-insertion trade-off (H4/H5).
- **E4:** list size (about 10–500) × relevance (0 / 25 / 100%).
- **Team decision:** add an E3 variant with *confusable* distractors to test H2 properly?
- **Final run:** the single locked test-split run with the settings chosen on dev.
