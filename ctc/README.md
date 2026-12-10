# CTC arm (Person 1): Metro-ASR Small + hotword decoding

## Pipeline

```bash
# 1. Run Metro once on a shared manifest; save log-probs + greedy output (GPU, ~2 min for 492 utts)
python ctc/dump_metro_logits.py --corpus ../ArzEn_SpeechCorpus_1.0 \
    --manifest manifests/dev_terms_v1.tsv --model-dir ../models/metro-small --out ../outputs/metro_dev_terms
python ctc/check_step1.py --run ../outputs/metro_dev_terms --model-dir ../models/metro-small

# 2. Decode the saved log-probs (CPU). No --lists = E0 (beam, no biasing)
python ctc/decode_hotwords.py --run ../outputs/metro_dev_terms --model-dir ../models/metro-small \
    --lists lists/dev_terms_v1/E2.json --weight 10 --out ../outputs/metro_dev_terms/hyps/E2_w10.tsv

# 3. Score with the shared evaluation/metrics.py (see main README)
```

## Setup (what to cite in Methods)

| Item | Setting |
|---|---|
| Model | Metro-ASR Small, `mohammedaly22/Metro-ASR-Small` @ `7eec4c6`: Conformer-CTC, 61.6M params, FP32, 25 output frames/s |
| Vocabulary | 5,000 = SentencePiece BPE (4,997 pieces) + blank (id 0), unk (1), pad (2); model id = piece id + 3 |
| Audio | ArzEn utterance clips cut from the full recordings with Kaldi `segments`, 16 kHz mono |
| Features | Metro's own `LogMelFeatureExtractor`: n_fft 512, window 400, hop 160, 80 Slaney mels, log(clamp 1e-10), per-utterance mean/std normalisation; batch size 1 |
| Stored output | log-softmax per frame, float16; greedy decoding from the stored file matches live greedy on 492/492 (dev_terms) and 200/200 (dev200) utterances |
| Greedy (reference only) | argmax per frame, collapse repeats, drop blank |
| Beam decoder | pyctcdecode 0.5.0, **no language model**, beam width 100, beam_prune_logp −10, token_min_logp −5 |
| Labels | id order; blank → `""`; pieces keep their leading `▁`, so pyctcdecode merges subword pieces into words and whole-word / multi-word hotwords can match |
| Biasing | pyctcdecode `hotwords` = that utterance's list, `hotword_weight` = 10 (pyctcdecode default; the weight sweep is E5) |
| E0 | the same beam decoder with no hotwords (the baseline for all comparisons) |

The BPE ↔ whole-word issue was checked on real logits:
- E0 beam vs greedy: 406/492 outputs are identical. The rest differ only in a few subword merges (WER 8.68% vs 8.89%).
- With the oracle lists (E2), 35 of the 44 occurrences that E0 missed were recovered and none were lost. So hotwords do reach Metro's BPE output.

## Results: dev_terms_v1, weight 10

492 utterances, 9,775 reference words, 330 term occurrences. The 95% CIs come from a bootstrap over the 13 recordings. Lexicon: `terms_rare_v1`. Normalisation: `arzen_v1.2`.

| Condition | WER % | non-term WER % | term recall % | term precision % | term FI / 1k words |
|---|---|---|---|---|---|
| E0 (no list) | 8.68 [6.89, 10.64] | 8.80 | 86.7 [80.5, 92.9] | 99.3 | 0.20 (2) |
| E1 (full lexicon, 603) | 8.51 [6.95, 10.25] | 8.74 | 97.3 [94.9, 99.4] | 95.0 [92.5, 97.2] | 1.74 (17) |
| E2 (oracle) | 8.24 [6.65, 9.99] | 8.49 | 97.3 [94.9, 99.4] | 99.4 | 0.20 (2) |
| E3 (irrelevant, size-matched) | 8.68 | 8.80 | 86.7 | 99.3 | 0.20 (2) |

Paired differences vs E0 (95% CI by recording; a CI that excludes 0 means the difference is unlikely to be resampling noise):

| | WER | non-term WER | term recall | term precision | term FI / 1k |
|---|---|---|---|---|---|
| E1 − E0 | −0.16 pts [−0.43, +0.08] | −0.06 [−0.27, +0.13] | **+10.6 pts [+5.5, +15.4]** | **−4.3 pts [−6.4, −2.5]** | **+1.53 [+0.92, +2.14]** |
| E2 − E0 | **−0.44 pts [−0.69, −0.20]** | **−0.32 [−0.50, −0.14]** | **+10.6 pts [+5.5, +15.4]** | +0.1 [−1.2, +1.3] | 0.00 [−0.39, +0.42] |
| E3 − E0 | 0 (identical outputs) | 0 | 0 | 0 | 0 |

The control group alone (246 term-free utterances): E1 inserted 4 terms (0.98 per 1k words), raising WER from 9.20% to 9.42%. E2 and E3 left control unchanged.

Files: `results/ctc/dev_terms_w10/` (`<cond>_{all,term,control}.json`, `<cond>_vs_E0_all.json`, `decode_<cond>.json`).

## Observations (dev, preliminary; test is still locked)

1. **Relevant context helps (H1).** E2 recovers 35 of the 44 term occurrences E0 missed, and loses none (e.g. internship ×4, robot ×3, venice ×2, image processing, crossfit). Recall rises 86.7 → 97.3%, and Arabic (non-term) WER improves slightly but significantly.
2. **The full lexicon gives the same recall but costs precision (H3/H5 relevant).** E1 matches E2's recall but inserts 15 more terms (17 vs 2). Most are short or sound like something actually said: `kg` ×2, `ai` ×2, `lectures` ×2, `tas`, `mic`, `bye`, `acted`, `batman`, `assign`, `impress`. 4 of them happen in term-free utterances.
3. **Random irrelevant lists do nothing at this weight (H2 not supported in this form).** E3 changed 0 of 492 outputs at weight 10 and 20. At weight 40 it changed 2 outputs, through partial-word bonuses (`cs two` → `ts two` with `tag` listed), but still inserted no listed term.
   - The mechanism works (E1/E2 change outputs). Randomly drawn terms just get almost no support from the audio.
   - So false insertions depend on **how much a listed term sounds like the speech**, not on irrelevance alone. A *confusable* irrelevant list (terms close in sound or spelling to what was said) would test H2 more strictly. That is a design question for the team.
4. **Cost:** E0/E2/E3 decode 492 utterances in about 7 s on CPU. E1 (603 hotwords per utterance) takes about 230 s.

Weight 10 was not tuned. E5 will sweep it (e.g. 2–40) on dev, and E4 will vary list size × relevance.
