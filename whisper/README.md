# Whisper arm (Person 2)

Prompting experiments: a Whisper model receives a text prompt with an Arabic carrier sentence and a list of expected English terms. Whisper has no numeric bias strength, so E5 does not apply.

## Model comparison (step before prompting)

`Speech_Paper_corrected.ipynb` is the single, self-contained Colab notebook that compares five pretrained checkpoints (small, medium, large-v2, large-v3, large-v3-turbo):
- **Data:** the unchanged 492-utterance `manifests/dev_terms_v1.tsv`.
- **Decoding:** E0 only (no prompt), `language="ar"`, greedy decoding.
- **Order:** a 52-utterance pilot with technical checks runs first, then the full run.
- **Scoring:** the shared `evaluation/metrics.py`.
- **Resume:** the notebook resumes after a disconnect.

Open it in Colab with a T4 GPU and choose **Run all**. Instructions are in the notebook's first cell. Results go to `MyDrive/Speech/outputs/whisper_model_cmp_v1/`. Copy `results/scores/*.json` and `results/model_comparison.csv` from there into `results/whisper/model_cmp_v1/`.

The previous version of this notebook (the large-v3 prompting pipeline, with its outputs) is preserved as `../Speech/Speech_Paper_results.ipynb`.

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
