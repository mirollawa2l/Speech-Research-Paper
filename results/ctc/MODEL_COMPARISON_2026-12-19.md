# CTC arm: choosing a replacement for Metro (2026-12-19)

> **Scored with rule v1.2.** Current numbers (rule v1.3) are in `results/RESULTS_v1.3.md`. The conclusions are unchanged.

**Status: draft for the team. The choice depends on one open question (section 5).**

Data: `manifests/dev_terms_v1.tsv` (492 dev utterances, 13 recordings, 9,775 reference words, 330 term occurrences). Scoring: `evaluation/metrics.py`, normalisation `arzen_v1.2-provisional`, 95% CIs by recording (1,000 bootstrap draws, seed 0). The test split was not used. All percentages are on dev.

## 1. Summary

1. **Metro has to be replaced or reported with a serious limitation.** Its training set contains about 83% of ArzEn dev sentences and 85% of test sentences, so its 8.9% WER is not a fair result.
2. **Recommendation: use the CTC head of Sirocco-ASR-v1**, provided its authors confirm that ArzEn was not in its training data.
   - It is the only alternative we tested that writes English terms reliably enough for this study (term recall 47.6% without hotwords).
   - It responds strongly to hotwords: 47.9% → 87.0% term recall with the correct terms.
3. **MMS and Omnilingual do not fit the task.** MMS never writes English. Omnilingual mostly writes English in Arabic letters or mixes scripts inside words, and finds 3% (300M) and 8% (1B) of terms.

## 2. Models compared

| | Metro-ASR-Small | Sirocco-ASR-v1 (CTC head) | Omnilingual CTC 300M | Omnilingual CTC 1B | MMS-1b-all (`ara`) |
|---|---|---|---|---|---|
| Built for | Egyptian Arabic-English | Arabic and its dialects, with English/French words | 1,600+ languages | 1,600+ languages | 1,100+ languages |
| Architecture | Conformer-CTC | Encoder + attention decoder + CTC head; we use the encoder and CTC head only | wav2vec2-style CTC | wav2vec2-style CTC | wav2vec2 CTC + language adapter |
| Parameters | 61.6M | 2.1B in total | 325M | 975M | 1B |
| Output units | 5,000 BPE pieces | 16,384 BPE pieces | 9,812 characters | 9,812 characters | 121 characters (no `q`) |
| Output frames per second | 25 | 12.5 | 50 | 50 | 50 |
| ArzEn in training data | **Yes, confirmed** | **Not stated by the authors** | None known | None known | None known |
| Licence | see model card | CC BY-NC 4.0 | Apache 2.0 | Apache 2.0 | CC BY-NC 4.0 |
| Source | [model](https://huggingface.co/mohammedaly22/Metro-ASR-Small) | [model card](https://huggingface.co/AI71ai/Sirocco-ASR-v1), no paper yet | [paper](https://arxiv.org/abs/2511.09690) | [paper](https://arxiv.org/abs/2511.09690) | [paper](https://arxiv.org/abs/2305.13516) |

Screened out before testing: Verto (a converted copy of Metro, so also leaked), and the Egyptian wav2vec2-XLSR, Egyptian HuBERT and NVIDIA Arabic FastConformer models (Arabic-only output).

## 3. Without hotwords (E0, greedy)

| | WER % | CER % | English recall % | Term recall % | Term false insertions |
|---|---|---|---|---|---|
| Metro (leaked) | 8.89 [7.1, 10.9] | 4.37 | 91.5 | 85.8 [79.2, 92.1] | 2 |
| **Sirocco, CTC head** | **24.91 [22.8, 27.1]** | **8.75** | **58.7** | **47.6 [39.9, 53.7]** | 10 |
| Omnilingual 300M | 66.19 [61.3, 70.5] | 37.32 | 3.4 | 3.0 [0.9, 5.4] | 1 |
| Omnilingual 1B | 55.16 [49.5, 60.3] | 32.15 | 11.1 | 7.9 [4.6, 11.5] | 5 |
| MMS-1b-all | 84.02 [81.7, 86.4] | 48.69 | 0.0 | 0.0 | 0 |

Examples:

| Reference | Sirocco | Omnilingual 300M | Omnilingual 1B | MMS |
|---|---|---|---|---|
| Gulf English School هي مدرسة جديدة | Gulf Englishchool هي مدرسة جديدة | گلف انگلش سکول ہے مدرسک زیت | جولف إنجليش سكول هي مدرسة جديدة | غل في إنجلش سكول لمدرس اجديد |
| لو عندنا تمارين بنخلص التمارين وبعدين نروح | (identical) | لو عندنا تمارين بنخلاص التمارين وبعدين نروح | الي عندنا تمارين بنخلص التمارين وبعدين نروح | لعندين تمرين بن خلاص تمرين بدن روح |

Sirocco's full model (attention decoder + CTC) got all 11 English words right on a 5-clip check, against 8 of 11 for its CTC head. We use the head alone because hotword decoding needs CTC output.

## 4. Hotwords (E0–E3, weight 10, beam 100, no language model)

| Condition | Metro WER | Metro term recall | Metro FI | Sirocco WER | Sirocco term recall | Sirocco term precision | Sirocco FI |
|---|---|---|---|---|---|---|---|
| E0 no list | 8.68 | 86.7 | 2 | 24.50 | 47.9 | 94.1 | 10 |
| E1 all 603 terms | 8.51 | 97.3 | 17 | 22.73 | 85.5 | 85.7 | **47** |
| E2 correct terms only | 8.24 | 97.3 | 2 | 22.74 | **87.0** | 94.4 | 17 |
| E3 wrong terms, same size | 8.68 | 86.7 | 2 | 24.50 | 47.9 | 94.1 | 10 |

FI = term false insertions (count). Paired differences for Sirocco, with 95% CIs:

| | WER (points) | Term recall (points) | Term precision (points) | Term FI per 1,000 words |
|---|---|---|---|---|
| E1 − E0 | −1.8 [−2.0, −1.6] | +37.6 [34.7, 41.2] | −8.3 [−11.9, −4.3] | +3.8 [2.4, 5.0] |
| E2 − E0 | −1.8 [−1.9, −1.6] | +39.1 [35.8, 43.0] | +0.4 [−2.2, +2.7] | +0.7 [0.2, 1.2] |
| E3 − E0 | 0 | 0 | 0 | 0 (all 492 outputs unchanged) |

**Reading:**
- The pattern seen with Metro repeats on a different model. Relevant terms help, the full list gives similar recall but more false insertions, and random wrong terms change nothing.
- Sirocco leaves much more room for improvement than Metro (172 missed terms against 44), so effects are easier to measure.
- E2 recovered 129 term occurrences and lost none.
- Omnilingual with the correct terms (E2, lowercase list) reaches 33.6% term recall at 300M (from 3.0%, WER 63.6%) and 34.5% at 1B (from 7.9%, WER 53.3%). The larger model does not help the hotwords much, because the limit is the script it writes in.

### Two settings specific to Sirocco
1. **Capital letters.** Sirocco writes capitals ("Gulf"), while our lists are lowercase. Each listed term was therefore boosted in lowercase, Capitalised, Title and UPPER form (`--case-variants`). Without this, E2 recall is 83.6% instead of 87.0%.
2. **The article joined to English words.** Sirocco often writes `الhobbies`, which our scoring counts as a missed term. Part of the hotword gain comes from separating it, not from better recognition. As a check, we also scored with a space placed between touching Arabic and Latin letters:

| Split scoring | WER | Term recall | FI |
|---|---|---|---|
| E0 | 22.18 | 61.2 | 17 |
| E1 | 21.44 | 89.1 | 48 |
| E2 | 21.14 | 90.6 | 21 |
| E3 | 22.18 | 61.2 | 17 |

With this rule, E2 − E0 in term recall is **+29.4 points [25.5, 33.8]**: still large, but 10 points smaller. The conclusions do not change.

## 5. Open questions before adopting Sirocco

1. **Was ArzEn in its training data? (Decisive.)** The authors checked for overlap with six leaderboard test sets; ArzEn is not one of them, and the base model's data is not public. An email to the authors is drafted but not sent.
   - Our own check was inconclusive. If Sirocco had trained on the leaked set, it should do better on the 416 utterances in that set than on the other 76. It does not (25.3% vs 22.8% WER). But Metro, which is known to be leaked, shows almost no gap either (8.8% vs 9.2%), so this check cannot rule leakage out.
2. **Scoring rule for `الhobbies`.** The team should decide whether to split touching Arabic and Latin letters for all models. `evaluation/normalize.py` was not changed.
3. **Scope of the claim.** Sirocco's CTC head is one part of a larger model. The paper should say so, and not present these numbers as Sirocco's full accuracy.

## 6. If the authors say ArzEn was used, or do not answer

Keep Sirocco and Metro as two models with a stated limitation, and report relative effects (E1–E3 against E0) and not absolute WER. No model we tested is both confirmed free of ArzEn and able to write English terms well.

## 7. Reproduce

```bash
# Sirocco: venv with torch 2.8 and transformers 5.14.1
python ctc/dump_sirocco_logits.py --corpus ../ArzEn_SpeechCorpus_1.0 --manifest manifests/dev_terms_v1.tsv --out ../outputs/sirocco_dev_terms
python ctc/decode_hotwords.py --run ../outputs/sirocco_dev_terms --labels ../outputs/sirocco_dev_terms/labels.json \
    --lists lists/dev_terms_v1/E2.json --case-variants --weight 10 --out ../outputs/sirocco_dev_terms/hyps/E2_case.tsv
# MMS:          ctc/dump_mms_logits.py   (Windows, transformers 4.51.3)
# Omnilingual:  ctc/dump_omni_logits.py  (WSL Ubuntu, omnilingual-asr 0.1.0, fairseq2 0.6)
```

The new options in `decode_hotwords.py` are off by default; a Metro E2 re-run gave identical output on 60 of 60 utterances. E1 with Sirocco took about 40 minutes when first run; after a later speed-up (identical output) it takes 7 seconds.
