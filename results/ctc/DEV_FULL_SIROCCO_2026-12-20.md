# Sirocco on the full ArzEn dev set (E0 and E1, 2026-12-20)

> **Scored with rule v1.2.** Current numbers (rule v1.3) are in `results/RESULTS_v1.3.md`. The conclusions are unchanged.

All 1,402 dev utterances (13 recordings, 24,717 reference words), `manifests/dev_full.tsv`. Test split not used.
E1 = the full 603-term list, built from train only, so no dev answers are used. The decoding settings were studied on 492 of these clips, so this is not a held-out result.
**Provisional:** valid only if Sirocco was not trained on ArzEn (authors asked, answer pending).

| Condition | WER [95% CI] | CER | English recall | Term recall | Term precision | False insertions |
|---|---|---|---|---|---|---|
| E0, no list | 23.26 [21.7, 24.9] | 8.25 | 60.1 | 47.9 | 93.5 | 11 |
| E1, weight 10 | 22.54 [21.0, 24.1] | 8.26 | 65.5 | 85.5 | 78.8 | 76 |
| E1, weight 4 | 22.57 [21.0, 24.1] | 8.01 | 64.5 | 78.8 | 85.8 | 43 |

E1 vs E0: WER -0.72 [-0.84, -0.63] at weight 10 and -0.70 [-0.83, -0.59] at weight 4. Weight 4 gives the same WER gain with 43 instead of 76 false insertions, but 6.7 points less term recall.
All 330 term occurrences are in the 492 dev_terms clips, so recall is the same as there; the other 910 clips only add chances for false insertions.

## Effect of text clean-up on WER

| Normalisation (`evaluation/wer_sensitivity.py`) | E0 | E1, weight 10 | E1, weight 4 |
|---|---|---|---|
| project default | 23.26 | 22.54 | 22.57 |
| touching Arabic/Latin letters split | 21.60 | 21.38 | 21.26 |
| article joined to the English word | 23.29 | 23.60 | 23.32 |
| minimal (joined, no Arabic letter unification) | 29.40 | 29.71 | 29.43 |

**The WER gain from the list depends on the clean-up:** it disappears when the article is joined to English words. Term recall is the robust result, not WER.

## Published dev-set WERs

| System | Trained on ArzEn? | dev WER |
|---|---|---|
| Hamed et al. 2021, best end-to-end system in their tables | yes | 31.6 |
| SAGE + LM (arXiv 2506.22143) | no | 43.0 |
| USM, as reported in SAGE | no | 47.9 |
| Whisper large-v2, as reported in SAGE | no | 53.5 |
| **Sirocco CTC, E0 (ours)** | **unknown** | **23.3 (21.6-29.4 depending on clean-up)** |

Sirocco is below all of these under every clean-up tried, but their exact text clean-up is not reproduced here. Any claim needs the authors' answer and one final run on the locked test split. The low WER is Sirocco's own; our contribution is the effect of the lists.

Note: Heakl et al. (2024) describe their test set as 1,402 sentences, which is the size of the dev split, so their 31.1% may be a dev result.
