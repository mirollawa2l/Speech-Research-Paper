# Project context: contextual biasing for Arabic-English technical ASR

## What this project is
University research project (team of 4, paper due about 3 weeks after Dec 9 2026). Title: "Selective Contextual Biasing for Arabic-English Technical Speech Recognition: Vocabulary Relevance and False Insertions".
Question: how do vocabulary relevance, list size and bias strength (where supported) affect recognition of rare Arabic-English technical terms and general Arabic accuracy? Also measure false insertions (listed terms that were not spoken).
Contribution is empirical (controlled comparison and a reusable evaluation protocol), not a new architecture.

## Hard constraints
- Existing datasets only (ArzEn). No new recordings.
- Inference only with pretrained models. No fine-tuning.
- Limited GPU. Prefer saving logits once and sweeping decoders on CPU.
- Whisper prompting and CTC hotword decoding are two separate arms. Never combine them.
- Tune on dev only. The test split (1,470 utterances) stays locked until the final single run.

## Data (ArzEn)
- Splits: train 3,344 / dev 1,402 / test 1,470 utterances.
- Audio must be utterance-level 16 kHz clips at `processed/audio_16k/{utt_id}.wav`. The manifest column `wav_file` points to the FULL interview recording: never score against it (this bug already happened).
- Raw transcripts stay untouched. Normalisation is applied at scoring time only.
- Annotation marks in train transcripts: 453 bracketed tags in total, of which `[HES]` accounts for 299; `+` occurs 1,394 times and `*` 307 times. The meanings of `+` and `*` have not been established; do not assume them.
- Technical-term density in ArzEn is not yet measured. Fallback if it is too low: narrow to rare English-origin terms.

## Current status (keep these separate)
- DONE: Metro vs Verto comparison on 20 dev utterances. This is a small sanity check, not a corpus-wide result.
- PLANNED, NOT DONE: fixed-seed 200-utterance dev evaluation (`dev200`) across the CTC models and Whisper models.
- Whisper results from earlier runs did not make sense and must be redone.
- DONE: synthetic pyctcdecode tests (hotwords work without KenLM on synthetic logits; a high weight caused repeated false insertions there).
- NOT DONE: contextual decoding with real Metro logits. Unresolved: SentencePiece BPE compatibility, token mapping, blank handling and word reconstruction. pyctcdecode works on whole words while Metro uses 5,000 BPE tokens, so do not assume hotwords work on Metro until tested.
- Teammate's normalisation rules have not been received.

## Models
- CTC arm: Metro-ASR Small (Conformer-CTC, 61.6M params, 5,000-token SentencePiece BPE) and Verto (INT8 ONNX export).
- Verto preprocessing in Python was validated against the original JavaScript implementation on ONE sample only. Do not assume Metro uses the same preprocessing; check Metro's own preprocessing separately.
- Whisper arm: prompting with context lists (several Whisper models were tested earlier; results need redoing).

## Scripts (this folder)
- `common.py`: `normalize()`, term matching, per-utterance metrics, bootstrap CIs. Use it for every model's references and outputs.
- `dataset_audit.py`: dataset and English-term inventory per split (tested on synthetic manifests only).
- `candidates_from_train.py`, `make_term_lists.py`: lexicon candidates and per-utterance context lists so CTC and Whisper get identical lists.
- `decode_hotwords.py` (CTC from saved logits), `decode_whisper.py` (prompting), `evaluate.py` (metrics). Not yet run on real data.
- LEGACY / OUT OF SCOPE: `train_ctc.py`, `decode_ctc.py` (fine-tuning plan; the project is inference-only). Do NOT run or modify them.
- See `README.md` for the step order and decision sheet.

## Text normalisation
Current implementation is `common.normalize` (NFKC, tag removal, diacritic and tatweel removal, alef/ya/ta-marbuta unification, Latin lowercasing, punctuation and `+`/`*` treated as separators, glued Arabic/Latin tokens split). It is not final: treatment of `+` and `*` needs checking, and the teammate's rules are pending. Score ALL models' raw outputs with the same function.

## Experiments (unchanged)
E0 no list; E1 full lexicon; E2 only terms in the utterance (oracle upper bound); E3 size-matched irrelevant terms; E4 list sizes x relevance; E5 bias-strength sweep (CTC only; Whisper has no documented numeric strength).
Metrics: WER, CER, non-term WER, English-token and technical-term precision/recall, false insertions per 1,000 words, bootstrap CIs. Compare relative effects within each model, not absolute WER between architectures.

## Lexicon and leakage rules
- Build lexicons ONLY from training transcripts and external glossaries. Never from dev references or test text.
- Dev references may be used only after the lexicon is frozen, to identify the term-rich evaluation subset (`dev_terms`).

## Working rules for Claude Code
- Never edit raw data or transcripts. Write outputs to new files.
- Report results with file names and sample sizes; label small samples and synthetic tests as such.
- Do not claim a script works until it has run on real data; say what was and was not tested.
- Keep scripts runnable from the command line with explicit paths.
