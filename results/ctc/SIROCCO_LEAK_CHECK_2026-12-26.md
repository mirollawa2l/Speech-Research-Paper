# Were Sirocco and QwenCleo trained on ArzEn? Two checks (2026-12-26)

**Why:** Sirocco's training data is not public (model card: about 36,000 h, no corpora named; its base model, Cohere Transcribe Arabic, names none either). Its authors did not reply to two emails (19 and about 23 Dec). No paper exists yet.

**Result: no sign that Sirocco has seen ArzEn.** This is evidence, not proof; the paper should say so.

## Check 1: does it copy ArzEn transcripts word for word?

A model trained on a corpus tends to reproduce its sentences exactly. Metro, trained on ArzEn text, is the positive control. Same 492 dev clips, no list, scoring v1.3.

| Model | Clips transcribed exactly | Exactly, 12+ words |
|---|---|---|
| Metro (trained on ArzEn) | 32% | 27% |
| Sirocco | 15% | 5% |
| Whisper large-v3 | 3% | 0% |

## Check 2: is it better on ArzEn's training split than on dev?

300 clips from the training split (seed 0, `dataset/make_manifest.py`), compared with the 492 dev clips. Whisper large-v3 is the control: it is assumed not to have seen ArzEn, so any gap it shows comes from the clips themselves. 95% CIs from 2,000 bootstrap draws over recordings.

| Model | Measure | dev | train | train minus dev | relative |
|---|---|---|---|---|---|
| Sirocco | WER | 22.6 | 18.6 | -4.0 [-6.9, -0.9] | -18% |
| Sirocco | CER | 8.5 | 5.6 | -2.9 [-4.3, -1.7] | -35% |
| Sirocco | Arabic-only CER | 6.9 | 5.3 | -1.7 [-2.9, -0.6] | -24% |
| Whisper large-v3 | WER | 66.4 | 51.8 | -14.6 [-26.2, -3.4] | -22% |
| Whisper large-v3 | CER | 47.3 | 34.4 | -12.8 [-24.3, -1.5] | -27% |
| Whisper large-v3 | Arabic-only CER | 50.2 | 33.3 | -16.8 [-31.0, -3.6] | -34% |

Both models do about 20-35% better on the training clips, so the training recordings are easier. Sirocco's gap is no larger than the control's. Clip length does not explain it (Sirocco dev WER reweighted to the training clips' length mix: 22.2).

## QwenCleo (prompting arm), same checks

QwenCleo-ASR (`mohammedaly22/QwenCleo-ASR`, rev 50f6b901) is by the author of Metro, which was trained on ArzEn. Its card names no datasets, only "hundreds of hours of Egyptian podcast speech". Decoded locally with the settings of `e0_alt_asr_colab_v2 (1).ipynb`; dev E0 reproduces the notebook (WER 30.50, term recall 63.03).

| Check | Metro (trained on ArzEn) | QwenCleo | Whisper large-v3 |
|---|---|---|---|
| Dev clips transcribed exactly, 12+ words | 27% | **1%** | 0% |
| Train vs dev, relative CER | | **-12%** [-5.1, +1.2 points] | -27% |
| Train vs dev, relative Arabic-only CER | | **-14%** [-6.2, +1.2 points] | -34% |

**Result: no sign that QwenCleo has seen ArzEn.** Its train-dev gap is smaller than the control's and its confidence interval includes zero.

## Limits

- A model trained on all of ArzEn, including dev and test, would show no train-dev gap. Check 1 covers that case, but only for word-for-word memorisation.
- Whisper's training data is not public either; it is assumed clean because it predates the ArzEn-derived datasets and writes ArzEn's English words in Arabic letters.

## Suggested wording for the paper

> Sirocco's training data is not public, and its authors did not answer our enquiry. Two checks found no sign of exposure to ArzEn: it reproduces far fewer dev transcripts verbatim than a model known to be trained on ArzEn text (5% vs 27% of utterances with 12 or more words), and its advantage on ArzEn's training split over dev is no larger than that of Whisper large-v3 (relative CER reduction 35% vs 27%; Arabic-only 24% vs 34%).

Outputs (not committed): `../outputs/sirocco_train300/`, `../outputs/whisper_train300/`, `../outputs/qwencleo/`.
