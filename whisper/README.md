# Whisper arm (Person 2)

Prompting experiments: a Whisper model receives a text prompt with an Arabic carrier sentence and a list of expected English terms. Whisper has no numeric bias strength, so E5 does not apply.

## Model comparison (step before prompting)

`Whisper_tests_results_v2.ipynb` is the self-contained Colab notebook that compares five pretrained checkpoints (small, medium, large-v2, large-v3, large-v3-turbo):
- **Data:** the unchanged 492-utterance `manifests/dev_terms_v1.tsv`.
- **Decoding:** E0 only (no prompt), `language="ar"`, greedy decoding.
- **Order:** a 52-utterance pilot with technical checks runs first, then the full run.
- **Scoring:** the shared `evaluation/metrics.py`.
- **Resume:** the notebook resumes after a disconnect.

Open it in Colab with a T4 GPU and choose **Run all**. Instructions are in the notebook's first cell. Results go to `MyDrive/Speech/outputs/whisper_model_cmp_v1/`. Copy `results/scores/*.json` and `results/model_comparison.csv` from there into `results/whisper/model_cmp_v1/`.

Result (full run, 492 utterances): large-v2 61.66% WER, large-v3 66.59%, medium 83.44%, turbo 84.98%, small 111.04%. large-v2 and large-v3 are statistically tied (difference +4.9 points, 95% CI [-1.1, +11.7]); large-v3 is used for the prompting experiments. See `AUDIT_2026-12-11.md`.

`Whisper_tests_results.ipynb` is the earlier version. Its 52-utterance pilot scores (large-v3 55.56%) are superseded: a cap-detection bug flagged every output as a loop and blocked the full run.

`compare_models.py` is a local command-line re-run of the same comparison (same decoding, cap rule and scoring), used to check the notebook independently:

```
python whisper/compare_models.py --corpus ../ArzEn_SpeechCorpus_1.0 --out ../outputs/whisper_model_cmp_v2 [--models small large-v3]
```

Needs `transformers==4.51.3` and `accelerate`, which are best installed in a separate environment.
It reproduced the notebook: small gave 10,845 vs 10,854 word errors, and the 20 large-v3 outputs printed in `Whisper_WER_Diagnosis.ipynb` matched 20/20.

## Other files

- `Whisper_Contextual_Biasing_Experiments.ipynb`: E0-E4 prompting with large-v3.
- `Whisper_WER_Diagnosis.ipynb`: why Whisper WER is high. Whisper translates or transliterates English terms and outputs MSA, and repetition loops inflate WER.
- `audit_tools.py`, `rescore_audit.py`: independent re-scoring of saved outputs.
- `tests.ipynb`: local environment tests only, not results.

## What this folder should contain

- Decoding script(s) for each condition (E0–E4)
- The exact prompts or prompt template, plus the model names and versions used
- Any extra packages, added to this README (e.g. `transformers`, `openai-whisper`, `faster-whisper`)

## Contract with the rest of the project

1. **Input:** the shared manifest `manifests/dev_terms_v1.tsv` (492 utterances; the main set for E0-E4).
   - Get clips with `python dataset/make_manifest.py ... --clips-dir ../processed/audio_16k`, or cut them in memory with `cut_clips()`.
   - Never transcribe the full recording.
2. **Output:** one TSV per condition with columns `utt_id`, `hyp_raw` (the raw model text) in `../outputs/` (not committed). Commit the small hyps TSVs and lists to `results/whisper/` so others can re-score them.
3. **Lists:** save the list given to each utterance as JSON (`{"utt_id": [terms]}`). It must be the same list the CTC arm gets for that condition.
4. **Score** with `evaluation/metrics.py` only (see the main README). Copy the summary JSONs into `results/whisper/`.

## Known issues from earlier runs

- Looping or repeated outputs made WER unreliable, so those runs must be redone.
- Record the settings used against looping (e.g. max new tokens, repetition handling) so they are identical across conditions.
- Earlier observation (150 dev utterances, large-v3, preliminary): even irrelevant English lists increased Latin-script output (a possible "script priming" effect). Worth measuring with E3 vs E0.
