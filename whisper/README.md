# Whisper arm (Person 2)

Prompting experiments: a Whisper model receives a text prompt with an Arabic carrier sentence and a list of expected English terms. Whisper has no numeric bias strength, so E5 does not apply.

## What this folder should contain

- Decoding script(s) for each condition (E0–E4)
- The exact prompts or prompt template, plus the model names and versions used
- Any extra packages, added to this README (e.g. `transformers`, `openai-whisper`, `faster-whisper`)

## Contract with the rest of the project

1. **Input:** the shared manifest `manifests/dev200_seed42.tsv`.
   - Get clips with `python dataset/make_manifest.py ... --clips-dir ../processed/audio_16k`, or cut them in memory with `cut_clips()`.
   - Never transcribe the full recording.
2. **Output:** one TSV per condition with columns `utt_id`, `hyp_raw` (the raw model text) in `../outputs/whisper_dev200/`.
3. **Lists:** save the list given to each utterance as JSON (`{"utt_id": [terms]}`). It must be the same list the CTC arm gets for that condition.
4. **Score** with `evaluation/metrics.py` only (see the main README). Copy the summary JSONs into `results/whisper/`.

## Known issues from earlier runs

- Looping or repeated outputs made WER unreliable, so those runs must be redone.
- Record the settings used against looping (e.g. max new tokens, repetition handling) so they are identical across conditions.
- Earlier observation (150 dev utterances, large-v3, preliminary): even irrelevant English lists increased Latin-script output (a possible "script priming" effect). Worth measuring with E3 vs E0.
