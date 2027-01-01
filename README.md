# Selective Contextual Biasing for Arabic–English Technical Speech Recognition

**Vocabulary Relevance and False Insertions**: a university research project (team of 4).

> **Status: work in progress.** Speech Processing course project. All results so far are on the ArzEn **development** set; the final evaluation on the locked test set is still to come. Current numbers: [`results/RESULTS_v1.3.md`](results/RESULTS_v1.3.md). A demo app is in [`demo/`](demo/).

**Research question:** how do vocabulary relevance, list size and bias strength (where supported) affect recognition of rare Arabic–English technical terms and general Arabic accuracy? We also measure **false insertions**, i.e. listed terms that appear in the output even though nobody said them.

The contribution is empirical: a controlled, inference-only comparison and a reusable evaluation protocol. It is not a new architecture.

---

## Ground rules (everyone)

1. **Existing data only:** ArzEn Speech Corpus v1.0. No new recordings.
2. **Inference only:** pretrained models, no fine-tuning.
3. **Two separate arms, never combined:** Whisper prompting (arm A) and CTC hotword decoding (arm B).
4. **Tune on dev only.** The **test split (1,470 utterances) stays locked** until one final run. Scripts refuse `--split test` unless you pass `--allow-test`.
5. **Same utterances, same references, same scoring for every model.** Select utterances with `dataset/make_manifest.py` and score with `evaluation/metrics.py`. Never use a private copy of the normalisation.
6. **No leakage:** lexicons come only from **train** transcripts and external glossaries, never from dev or test text. Dev references may be used only *after* the lexicon is frozen, to pick the term-rich subset and the E2 oracle lists.
7. **Never edit raw data.** Raw transcripts and raw model outputs are kept untouched; normalisation happens at scoring time.
8. **Label what you report:** sample size, file names, and whether a number is preliminary, synthetic or a small sanity check.
9. Compare **effects within a model** (e.g. E2 vs E0 for Metro). Don't rank architectures by absolute WER.

---

## Experiments

| ID | Condition | Question | Hypotheses |
|---|---|---|---|
| E0 | No context list (baseline) | Starting point for every comparison | anchor |
| E1 | Full technical lexicon | What a practitioner would do by default | H3 |
| E2 | Only the terms actually spoken (oracle) | Upper bound: does relevant context help? | H1 |
| E3 | Same-size list of irrelevant terms | How many false insertions appear? | H2 |
| E4 | List sizes × relevance (0 / 25 / 100 %) | Do bigger lists keep helping? | H3, H5 |
| E5 | Bias-strength sweep (**CTC only**) | Recall gain vs damage to normal Arabic | H4, H5 |

Hypotheses: **H1** relevant lists improve term recall · **H2** irrelevant lists raise false insertions · **H3** bigger lists do not always help · **H4** stronger bias can hurt normal Arabic · **H5** a balanced setting may exist.

**Metrics** (all from `evaluation/metrics.py`): WER, CER, English-token precision/recall, technical-term precision/recall, term false insertions per 1,000 words, list false insertions per 1,000 words, non-term WER, and 95% bootstrap CIs. `compare` gives paired CIs for differences.

---

## Team and folders

| Who | Role | Folder |
|---|---|---|
| Person 1 | **CTC**: Metro-ASR experiments E0–E3 (then E4–E5), biasing configurations, CTC analysis | `ctc/` |
| Person 2 | **Whisper**: prompting experiments, configurations and prompts, evaluation of gains and false insertions | `whisper/` |
| Person 3 | **Dataset**: ArzEn source, collection, statistics, splits, transcript conventions, term coverage, limitations | `dataset/` |
| Person 4 | **Scoring & Writing**: owns the shared evaluation pipeline, scores both arms consistently, CIs, comparison tables, Methods & Results drafts | `evaluation/`, `results/`, `paper/` |

```
Speech-Research-Paper/
├── README.md                 this file
├── requirements.txt          shared Python dependencies
├── manifests/                utterance selections shared by BOTH arms (IDs + raw refs)
│   ├── dev200_seed42.tsv     random dev sample (general accuracy)
│   └── dev_terms_v1.tsv      term-rich dev set: MAIN set for E0–E5
├── lists/                    context lists shared by BOTH arms
│   └── dev_terms_v1/         E1.json, E2.json, E3.json, lists_info.json
├── dataset/                  Person 3
│   ├── README.md             dataset documentation
│   ├── make_manifest.py      the ONLY way to select utterances / cut clips
│   └── make_dev_terms.py     builds manifests/dev_terms_v1.tsv
├── evaluation/               Person 4 (shared: change only by agreement)
│   ├── normalize.py          text normalisation, policy arzen_v1.3 (provisional)
│   ├── metrics.py            all metrics + bootstrap CIs (score / compare)
│   └── test_metrics.py       hand-worked tests: run after ANY change
├── lexicon/                  shared evaluation term list (train only)
│   ├── build_lexicon.py
│   ├── terms_rare_v1.txt     the frozen lexicon (603 terms)
│   ├── candidates_train.tsv  every candidate with counts and why it was kept or dropped
│   └── make_context_lists.py builds lists/<set>/E1–E3.json
├── ctc/                      Person 1
│   ├── README.md             CTC setup, E0–E3 results, observations
│   ├── dump_metro_logits.py  run Metro once, save log-probs + greedy output
│   ├── check_step1.py        saved-logit check + quick E0 WER/CER
│   └── decode_hotwords.py    beam search + hotwords from saved log-probs (CPU)
├── whisper/                  Person 2
│   └── README.md
├── results/                  small summary files only (JSON / tables), per arm
│   ├── ctc/                  incl. HANDOVER.md (CTC results for Person 4)
│   └── whisper/
├── paper/                    Person 4: drafts, figures, tables
└── docs/                     proposal, dataset report, CTC report, progress slides
```

---

## Setup

### 1. Local folder layout

Large files are **not** in git. Keep this layout next to the repo so the example commands work unchanged:

```
Research_Paper/
├── Speech-Research-Paper/          ← this repo
├── ArzEn_SpeechCorpus_1.0/         ← unzipped corpus (recordings/, ASR_files/, splits/)
├── models/metro-small/             ← Metro checkpoint (CTC arm only)
├── processed/audio_16k/            ← cut utterance clips (optional)
└── outputs/                        ← logits, raw hypotheses, per-utterance scores
```

Every script takes explicit paths, so other locations work too.

### 2. Python

Python 3.12 was used. From the repo folder:

```bash
pip install -r requirements.txt
```

For the CTC hotword decoder also run `pip install pygtrie && pip install --no-deps pyctcdecode==0.5.0`. The `--no-deps` stops it from downgrading numpy.

Whisper needs its own extra packages (see `whisper/README.md`).

On Windows, set `PYTHONIOENCODING=utf-8` (or run `chcp 65001`) so that Arabic prints correctly.

### 3. Data

Unzip `ArzEn_SpeechCorpus_1.0.zip` next to the repo. The recordings are already 16 kHz mono.

---

## Shared workflow

### Step A: pick utterances (once, shared)

```bash
python dataset/make_manifest.py --corpus ../ArzEn_SpeechCorpus_1.0 \
    --split dev --n 200 --seed 42 --out manifests/dev200_seed42.tsv \
    --clips-dir ../processed/audio_16k        # optional: write {utt_id}.wav clips
```

`manifests/dev200_seed42.tsv` is **already committed**. Use it as-is, so both arms use the same 200 dev utterances:
- 0.5–30 s each, 27.3 min in total
- 13 recordings
- 3,961 reference words after normalisation (v1.2)

Important ArzEn details (already handled by the script):

- Split membership: the `segments` recording ID (e.g. `C03-R01-S01`) must match `splits/<split>` **exactly**. This gives train 3,344 / dev 1,402 / test 1,470. Matching only `C03-R01` is wrong.
- `wav.scp` points to **full interviews**. Utterances must be cut using the `segments` start/end times. Never score a full recording against one utterance.

### Step B: run your model and write a hypothesis file

Each arm writes a UTF-8, tab-separated file with one row per manifest utterance:

| column | content |
|---|---|
| `utt_id` | from the manifest |
| `hyp_raw` | the model's **raw** output text (no normalisation, no cleanup) |

Put each condition in its own file, e.g. `outputs/whisper_dev200/E1.tsv`.

If you use a context list, also save it as JSON: `{"utt_id": ["term", ...], ...}`. Without it the false-insertion metric can't be computed.

### Step C: score (everyone uses the same commands)

```bash
# one system, CIs by recording (13 dev recordings -> wide CIs, but honest)
python evaluation/metrics.py score --refs manifests/dev200_seed42.tsv \
    --hyps ../outputs/whisper_dev200/E1.tsv --hyp-col hyp_raw \
    --terms lexicon/terms_rare_v1.txt --lists lists/dev_terms_v1/E1.json \
    --cluster rec_id --out ../outputs/whisper_dev200/E1_scores

# paired difference, B minus A (e.g. E2 vs E0)
python evaluation/metrics.py compare --refs manifests/dev200_seed42.tsv \
    --a ../outputs/x/E0.tsv --b ../outputs/x/E2.tsv \
    --terms lexicon/terms_rare_v1.txt --lists-b lists/dev_terms_v1/E2.json --cluster rec_id
```

`score` writes `<out>.json` (counts, metrics and CIs) and `<out>_utts.tsv` (per-utterance normalised text and counts, for error analysis). Copy the **JSON** into `results/<arm>/` and commit it. The per-utterance TSVs stay in `outputs/`.

How the metrics are defined (see the header of `evaluation/metrics.py`):

- Counts are stored per utterance. Corpus metrics are ratios of summed counts.
- Terms are normalised like the text and matched as whole-token sequences: longest first, no overlap, multi-word terms allowed.
- A term counts as recognised if it appears in the same utterance's hypothesis (bag match: word order is ignored).
- **Term false insertions** are evaluation terms that appear in the hypothesis more often than in the reference.
- **List false insertions** are the same, but for the terms in that utterance's context list.
- **Non-term WER** is the WER after deleting all term occurrences from both the reference and the hypothesis.
- CIs are 95% percentile bootstrap, 1,000 resamples, seed 0. Use `--cluster rec_id` to resample whole recordings.

---

## Text normalisation (`evaluation/normalize.py`)

Policy **`arzen_v1.3`, provisional** until the team confirms it. It is applied identically to references and hypotheses:

NFKC, removal of invisible characters → Arabic-Indic digits to ASCII → `[HES]`, `[LAUGHTER]`, `[HUM]` dropped (other tags kept as `[tag]`) → **`*` splits** (`bachelor*project` → `bachelor project`) → **`+` splits** (`ال+vacations` → `ال vacations`) → diacritics and tatweel removed → **touching Arabic and Latin letters split** (`الhobbies` → `ال hobbies`) → alef / ya unified, ta marbuta → ha → Latin lowercased → punctuation → space.

**Why `+` splits (decided 2026-12-09):** Metro writes the article apart from the English word (`ال vacations`). With the old *join* rule the reference became `الvacations`, so every case counted as an error and the English term was no longer a separate word for term matching. On Metro E0 dev200, WER was 14.8% with *join* vs 9.6% with *split*. The old rule is kept as the sensitivity profile `ARZEN_JOIN_CLITICS`.

**Why `*` splits (decided 2026-12-10):** in train, all 297 `*` marks join the words of an English compound (`ال+dream*job`, `ال+R*and*D`). Metro writes these with spaces (`ال dream job`), so deleting `*` (the old rule) made them unmatchable. Metro E0 WER on dev200 went from 9.64% to 8.79%. The old rule is kept as `ARZEN_STRIP_ASTERISK`.

**Why touching scripts split (decided 2026-12-20):** references mark the article with `+`, which we split, but Sirocco and sometimes Whisper write `الhobbies` as one word, so correctly heard terms counted as missed. References and lists are not affected. The old rule is kept as `ARZEN_V1_2`.

---

## Term lexicon (`lexicon/`)

**Definition (agreed 2026-12-10): rare English terms.** A term is an English token, or an English compound the annotators marked with `*`, that:
- occurs in the **train** transcripts, and
- is rare in general English: `wordfreq` zipf < 4.5, i.e. fewer than about 32 occurrences per million words.

Transcription tags are excluded. Rare names are included, because rare words are exactly what ASR gets wrong. No dev or test text is read.

- `terms_rare_v1.txt` has **603 terms** (554 single words, 49 compounds) with 1,596 occurrences in train. **Frozen:** don't edit it by hand; change the rule in `build_lexicon.py` and create a new version.
- `candidates_train.tsv` lists all 1,515 candidates and why each was kept or dropped.
- Known quirk: `wordfreq` estimates a phrase's frequency from its words. So `software development` (4.66) is dropped while `image processing` (4.34) is kept.
- **Low density in dev200:** only 45 term occurrences in 30 of the 200 utterances, too few for tight CIs. That is why `dev_terms` exists (below).

## Evaluation sets and context lists

**`manifests/dev_terms_v1.tsv`: the main set for E0–E5 (both arms).** It has 492 dev utterances (68.8 min) from all 13 dev recordings:
- **`group=term`**: all 246 dev utterances whose reference contains a lexicon term. They hold 330 term occurrences (117 distinct terms).
- **`group=control`**: 246 random term-free dev utterances (seed 42). These measure false insertions where no term was spoken.

Dev references were used here only to *find* utterances, after the lexicon was frozen. Score each group separately as well as together (filter the manifest by `group`).

**`lists/dev_terms_v1/`: the context list for every utterance and condition.** Use these files as they are, in both arms:

| File | Content | Size |
|---|---|---|
| `E1.json` | the full lexicon, identical for every utterance | 603 terms |
| `E2.json` | oracle: the lexicon terms in that utterance's reference; empty for control (E2 = E0 there) | 1–3 terms |
| `E3.json` | as many terms as E2, none sharing a word with the reference; control utterances get a size drawn from the term group | 1–3 terms |

E0 = no list. Terms are in normalised form and sorted. E3 is seeded per utterance (`42-<utt_id>`).

Whisper note: 603 terms will not fit a prompt budget. Person 2 must document how E1 is truncated or ordered for Whisper, and that is part of the E1 result.

Changing normalisation changes everyone's numbers. Agree on it as a team, bump `POLICY_VERSION`, run `python evaluation/test_metrics.py`, and re-score both arms.

---

## Status (update as you go)

CTC results for write-up: **`results/ctc/HANDOVER.md`** (Methods facts, tables, findings, caveats).

| Item | Status |
|---|---|
| Dataset splits verified (3,344 / 1,402 / 1,470) | done |
| Shared dev200 manifest (seed 42) | done: `manifests/dev200_seed42.tsv` |
| Normalisation | v1.3 provisional (`+`, `*` and touching Arabic/Latin letters split); `*` audit done on train |
| Metrics + bootstrap | done; 8 hand-worked tests pass (code check, not ASR results) |
| CTC E0 (Metro greedy, dev200) | done (v1.2): WER 8.79% [6.62, 11.72], CER 4.57% [3.16, 6.49], term recall 84.4% [67.5, 97.4] on only 45 term occurrences; CIs by recording → `results/ctc/E0_greedy_dev200.json` |
| Term lexicon (train only) | done: `lexicon/terms_rare_v1.txt`, 603 rare English terms |
| `dev_terms` set and E1–E3 lists | done: `manifests/dev_terms_v1.tsv`, `lists/dev_terms_v1/` |
| CTC E0 on dev_terms | done: WER 8.89% [7.12, 10.90]; term recall 85.8% [79.2, 92.1] on 330 occurrences; term precision 99.3%; 2 false insertions (0.20 per 1k words) → `results/ctc/E0_greedy_dev_terms_*.json` |
| CTC hotword decoding on real Metro logits | done: works with Metro's BPE labels (pyctcdecode, no LM); see `ctc/README.md` |
| CTC E0–E3 on dev_terms (weight 10) | done: E2 recall 86.7→97.3%, WER 8.68→8.24%; E1 same recall but 17 false insertions (vs 2); E3 changed nothing → `results/ctc/dev_terms_w10/` |
| CTC model | Metro was trained on ArzEn; replaced by Sirocco-ASR-v1 → `results/ctc/MODEL_COMPARISON_2026-12-19.md`. Its authors did not answer; two checks found no sign that Sirocco or QwenCleo saw ArzEn → `results/ctc/SIROCCO_LEAK_CHECK_2026-12-26.md` |
| **Current results, E0–E5 (Sirocco, Whisper large-v3)** | done on dev → **`results/RESULTS_v1.3.md`** |
| Prompting arm | Whisper large-v3 E0–E4 done (it translates English terms); QwenCleo-ASR E0–E3 on dev_terms and E0–E1 on the full dev set → `results/qwencleo/DEV_FULL_QWENCLEO_2026-12-27.md`; QwenCleo E4 to do |
| Demo app (Sirocco, term list on/off) | done → `demo/` |
| Test-split run | locked |

Earlier numbers in `docs/` (e.g. 23.3% WER on 20 dev utterances) come from a different, unknown sample and the old normalisation. Don't compare them with the table above.

---

## Git conventions

- Commit code, manifests, small result JSONs and docs. **Never** commit audio, logits, model weights or `outputs/` (`.gitignore` blocks them).
- Changes to `evaluation/` affect everyone: tell the team and run the tests first.
- Write clear commit messages: what changed and why.

---

## Citation and credits

**Data.** This project uses the ArzEn Speech Corpus:

> Injy Hamed, Ngoc Thang Vu and Slim Abdennadher. 2020. *ArzEn: A Speech Corpus for Code-Switched Egyptian Arabic-English.* In Proceedings of the 12th Language Resources and Evaluation Conference (LREC 2020).

```bibtex
@inproceedings{Hamed:2020:arzenspeechcorpus,
    title = "{ArzEn}: A speech corpus for code-switched {E}gyptian {A}rabic-{E}nglish",
    author = "Injy Hamed and Ngoc Thang Vu and Slim Abdennadher",
    booktitle = "Proceedings of the 12th Language Resources and Evaluation Conference (LREC)",
    year = "2020"
}
```

The corpus is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Files in this repository that contain ArzEn transcripts or are derived from them (`manifests/`, `lexicon/`, `lists/`, and transcript text in `results/`) are shared under the same licence, CC BY-SA 4.0. No audio from the corpus is included.

**Models** (used as-is, no training):
- Sirocco-ASR-v1: `AI71ai/Sirocco-ASR-v1`, revision `c3abe7b7` (CC BY-NC 4.0, non-commercial).
- QwenCleo-ASR: `mohammedaly22/QwenCleo-ASR`, revision `50f6b901`.
- Whisper large-v3: `openai/whisper-large-v3`.
- Metro-ASR Small: `mohammedaly22/Metro-ASR-Small`, revision `7eec4c6006b36ee014901f67d7caab7e16bad6dd` (MIT); dropped because it was trained on ArzEn.

**Tools:** pyctcdecode (CTC beam search with hotwords), Gradio (demo).

## Licence

The code in this repository is released under the MIT licence (see [`LICENSE`](LICENSE)). The ArzEn-derived data files listed above are under CC BY-SA 4.0. The models keep their own licences.
