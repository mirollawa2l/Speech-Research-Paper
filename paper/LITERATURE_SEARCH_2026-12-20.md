# Literature search: is the gap real? (round 1, 2026-12-20)

**Verdict: the gap holds, but is narrower than the proposal says.** No paper found varies the relevance, size and strength of a term list on Arabic-English speech. Several 2026 papers come close and must be cited, above all EGHR.

## Method

- Sources: arXiv API (8 queries) and OpenAlex (24 queries: 8 long, 16 short), published from 2020. OpenAlex indexes IEEE, ISCA, ACL Anthology, Elsevier and preprints.
- Query themes: Arabic + contextual biasing / hotword / keyword boosting / prompting / LM fusion / domain terms; Arabic-English code-switched ASR; code-switching + biasing; distractors, false insertions and list size; CTC hotwords; Whisper prompting for rare words.
- 344 unique records, filtered by keyword and then by title; abstracts read for the closest ones.
- **Limits:** IEEE Xplore, ISCA and ACL were not searched on their own sites. One person-round, no citation chasing. Unless marked "full text", papers were read as abstracts only.

## Closest work

| Paper | What it does | Why it is not our study |
|---|---|---|
| **EGHR**, Ismail et al., IEEE Access 2026, 10.1109/access.2026.3759335 | Recovers English words that ASR wrote in Arabic script. Tested on ArzEn, Mixat, ZAEBUC. English-term F1 on ArzEn 0.443 -> 0.630; counts false additions | Fixes the text after recognition, using a translation of the same audio. The abstract mentions no supplied term list, list size or bias strength |
| **Clinera**, 2026 preprint, 10.2196/preprints.96222 | Egyptian Arabic-English medical benchmark, 683 utterances, medical-term precision / recall | Evaluates systems; no biasing |
| **Talafha et al.**, Findings of ACL 2026 (arXiv 2511.18774) | Sentence prompts for Whisper on Arabic dialects, no training | No term lists |
| **Essam et al.**, 2026 (full text) | LM fusion for Whisper on Arabic | No term lists, WER only |
| **LLM-HB**, Interspeech 2026 (arXiv 2610.16579) | Hotword biasing for code-switching, with distractors | Mandarin-English; needs training |
| **XCB**, 2024 (arXiv 2408.10524) | Biasing second-language phrases | Mandarin-English; needs training |
| **cbias**, 2026 (arXiv 2612.12661) | Compares biasing methods, including CTC, with growing distractor lists | English only |
| **How to Recognize New Words**, 2026 (arXiv 2608.05759) | Whisper biasing vs speech LLMs (incl. Qwen3-ASR), up to 250 distractors | LibriSpeech, Earnings-21, Yodas; no Arabic |
| **ShArcEn**, 2026, 10.1109/isai-nlp71652.2026.11833391 | Egyptian Arabic-English business speech, 7 systems, WER 43.6-123.6% | Evaluates systems; no biasing |
| **Commercial ASR benchmark**, 2026 (arXiv 2605.19069) | 5 paid systems on Egyptian Arabic-English | Evaluates systems; no biasing |

## What this changes

1. **Not new on their own:** measuring English-term recognition or false additions on ArzEn (EGHR), medical-term recall in Egyptian-English (Clinera), list size and distractors in English (cbias, 2608.05759).
2. **New in combination:** relevance x size x strength of an explicit term list, on Egyptian Arabic-English, inference only, in both a CTC and a prompted model.
3. **Use this claim:** "To our knowledge, this is the first controlled study of how the relevance, size and strength of a supplied term list affect term recall and false insertions in Egyptian Arabic-English code-switched speech, using pretrained models without training."
4. Our list-size result (recall stable, precision falls as fillers grow) can be compared with the English results in cbias and 2608.05759.

## Published zero-shot WERs on ArzEn (SAGE, arXiv 2506.22143, Table 4, full text)

| Model | dev | test |
|---|---|---|
| MMS | 83.7 | 84.5 |
| Whisper large-v2 | 53.5 | 53.9 |
| USM | 47.9 | 47.9 |

Our MMS result (84.0 on dev_terms) is in line with theirs. Our Whisper large-v2 result (61.7) is higher; data subset, decoding and normalisation differ.

## Still to do

- Read EGHR in full (open access, IEEE): confirm it uses no supplied term list, and how it scores terms.
- Search ACL Anthology, IEEE Xplore and ISCA directly, and check papers citing EGHR, Talafha et al. and LLM-HB.
