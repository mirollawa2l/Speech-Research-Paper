# ArzEn dataset (Person 3)

This folder holds the dataset documentation and `make_manifest.py`. That script is the only way utterances are selected and clips are cut for both arms.

## Facts already verified locally (2026-12-09)

| Item | Value |
|---|---|
| Corpus | ArzEn Speech Corpus v1.0 (Hamed et al., LREC 2020), CC BY-SA 4.0 |
| Content | about 12 h of spontaneous Egyptian Arabic–English code-switched interviews, German University in Cairo |
| Audio | 38 recordings (`recordings/*.WAV`), 16 kHz mono PCM16 |
| Kaldi files | `ASR_files/text`, `segments`, `utt2spk`, `wav.scp` (6,216 utterances) |
| Splits | train 3,344 / dev 1,402 / test 1,470 utterances (recording-ID match, see below) |
| Split files | `splits/{train,dev,test}`: 88 / 13 / 13 recording IDs |
| Utterance length | 0.26–24.9 s; 34 utterances are under 0.5 s; none are over 30 s |
| Train annotation marks | 453 bracketed tags (`[HES]` 299, `[LAUGHTER]` 75, `[HUM]` 61, ...), 1,394 `+`, 307 `*` |

**Split rule:** match the full recording ID in `segments` (e.g. `C03-R01-S01`) against the split file. Matching on `C03-R01` alone gives wrong, overlapping counts.

## To document (Person 3)

- [ ] Source, collection procedure, speakers and interview topics
- [ ] Language characteristics and code-switching types (inter-/intra-sentential, intra-word)
- [ ] Statistics per split: hours, utterances, words, English-token rate, speakers
- [ ] Transcript conventions: meaning of `+` (clitic boundary, now split by the normaliser) and `*` (still unverified; the asterisk audit is pending), plus the tags
- [ ] Technical-term coverage: how many technical terms per split (decides whether we narrow to rare English-origin terms)
- [ ] Limitations: conversational rather than technical domain, recording conditions, speaker overlap between splits

`evaluation/normalize.py` provides `marker_inventory()` for the `+` / `*` / tag audit. Run it on **train** transcripts only.
