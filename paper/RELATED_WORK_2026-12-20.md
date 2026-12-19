# Essam et al. (2026) and published ArzEn results vs our work

> **Scored with rule v1.2.** Current numbers (rule v1.3) are in `results/RESULTS_v1.3.md`. The conclusions are unchanged.

## Essam et al. (2026), full text read

N. Essam, W. Ali, K. Wassif, S. M. Abdou Essawy, H. Mobarz. Confidence Gated Fusion: Dynamic Language Model Integration for Adapting Pretrained Multilingual ASR Models with Text-Only Data. Procedia Computer Science 275 (2026) 301-308. doi:10.1016/j.procs.2026.01.037

They add an external language model (LM) to Whisper during decoding. Confidence Gated Fusion (CGF) sets the LM's weight at each step from Whisper's uncertainty, so no weight tuning is needed. The Egyptian LM is trained on about 417 million words of Twitter text.

| | Essam et al. | Ours |
|---|---|---|
| Extra knowledge | A trained LM for the whole dialect or domain | A short explicit term list, no training |
| Models | Whisper small to large-v3 | CTC (Sirocco) and prompted Whisper, separately |
| Speech | MSA, Egyptian, court proceedings | Egyptian Arabic-English code-switching (ArzEn) |
| Varied | Fusion method, model size, beam size | Relevance, list size, bias strength |
| Measured | WER and speed | WER, CER, term recall and precision, false insertions, CIs |

Not reported in their paper: English or code-switched words, term-level recall, false insertions, list relevance or size, confidence intervals.

Their stated limitation points at our topic: CGF "may underutilize the LM when both ASR uncertainty is low but the prediction is incorrect, particularly for rare words or proper nouns" (section 6.2).

### Their WER (Whisper large-v3, beam 5, Table 3)

| Test set | Baseline | Tuned fusion | CGF |
|---|---|---|---|
| MASC Clean, Egyptian (0.24 h) | 23.61 | 13.95 (-40.9%) | 14.49 (-38.6%) |
| MASC Noisy, Egyptian (1.13 h) | 35.15 | 33.30 (-5.3%) | 32.23 (-8.3%) |
| Judicial (1.76 h) | 28.46 | 19.08 (-33.0%) | 20.23 (-28.9%) |

### Our WER (ArzEn dev_terms, 492 utterances)

| Model | No list | Correct terms only (E2) | Full list (E1) |
|---|---|---|---|
| Sirocco CTC, weight 10 | 24.50 | 22.74 (-7.2%) | 22.73 (-7.2%) |
| Whisper large-v3, prompt | 66.59 | 64.13 (-3.7%) | 62.67 (-5.9%) |

**These WERs cannot be ranked against each other:** different speech, models, normalisation and goals. An LM can fix any word; our lists target 330 rare-term occurrences in 9,775 words, so WER can only move a little. Our main effect is term recall (47.9 -> 87.0%). The same Whisper large-v3 gets 23.6-35.2% on their Egyptian sets and 66.6% on ours, which suggests our data is much harder for it, though settings also differ (beam 5 vs greedy).

## Published WERs on ArzEn itself

| System | Trained on ArzEn? | dev | test |
|---|---|---|---|
| Hamed et al. (2021), system combination | yes | - | 30.6 |
| Heakl et al. (2024), Whisper medium | yes | - | 31.1 |
| ArTST v3 multilingual (arXiv 2411.05872) | yes | - | 27.43 (split not stated in the table) |
| SAGE + LM (arXiv 2506.22143) | no | 43.0 | 43.4 |
| Sirocco CTC, E0 (ours) | **unknown** | 24.5 (term-rich subset) | locked |

Ours is a dev subset with half its utterances chosen for rare terms, and our own normalisation. Do not claim a better WER than these papers.

## Is there a gap?

Yes, on the searches so far, if worded narrowly. Closest work:
- **Talafha et al. (2026)**, Zero-Shot Context-Aware ASR for Diverse Arabic Varieties: prompts Whisper with whole sentences for Arabic dialects, including Egyptian. Not term lists.
- **LLM-HB** (arXiv 2610.16579, Oct 2026): hotword biasing for code-switching, but Mandarin-English and it needs training. Reports a setting with 15 distractors.
- **Essam et al. (2026)**: above.

Safe wording: "To our knowledge, no prior work measures how the relevance, size and strength of a term list affect term recall and false insertions in Egyptian Arabic-English code-switched speech, without training."

Avoid: "first contextual ASR for Arabic", "first hotword biasing for code-switching".
See `LITERATURE_SEARCH_2026-12-20.md` for the first round of the systematic search, including closer papers (EGHR, Clinera). The proposal's note that Essam et al. was not read can now be removed.
