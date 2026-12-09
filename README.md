# Selective Contextual Biasing for Arabic–English Technical Speech Recognition

**Vocabulary Relevance and False Insertions**: a university research project (team of 4).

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
│   └── dev200_seed42.tsv
├── dataset/                  Person 3
│   ├── README.md             dataset documentation
│   └── make_manifest.py      the ONLY way to select utterances / cut clips
├── evaluation/               Person 4 (shared: change only by agreement)
│   ├── normalize.py          text normalisation, policy arzen_v1.1 (provisional)
│   ├── metrics.py            all metrics + bootstrap CIs (score / compare)
│   └── test_metrics.py       hand-worked tests: run after ANY change
├── ctc/                      Person 1
│   ├── dump_metro_logits.py  run Metro once, save log-probs + greedy output
│   └── check_step1.py        saved-logit check + quick E0 WER/CER
├── whisper/                  Person 2
│   └── README.md
├── results/                  small summary files only (JSON / tables), per arm
│   ├── ctc/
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
- 3,942 reference words after normalisation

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
    --terms lexicon/terms.txt --lists ../outputs/lists/E1.json \
    --cluster rec_id --out ../outputs/whisper_dev200/E1_scores

# paired difference, B minus A (e.g. E2 vs E0)
python evaluation/metrics.py compare --refs manifests/dev200_seed42.tsv \
    --a ../outputs/x/E0.tsv --b ../outputs/x/E2.tsv \
    --terms lexicon/terms.txt --lists-b ../outputs/lists/E2.json --cluster rec_id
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

Policy **`arzen_v1.1`, provisional** until the asterisk (`*`) audit is done. It is applied identically to references and hypotheses:

NFKC, removal of invisible characters → Arabic-Indic digits to ASCII → `[HES]`, `[LAUGHTER]`, `[HUM]` dropped (other tags kept as `[tag]`) → `*` deleted (word kept) → **`+` splits** (`ال+vacations` → `ال vacations`) → diacritics and tatweel removed → alef / ya unified, ta marbuta → ha → Latin lowercased → punctuation → space.

**Why `+` splits (decided 2026-12-09):** Metro writes the article apart from the English word (`ال vacations`). With the old *join* rule the reference became `الvacations`, so every case counted as an error and the English term was no longer a separate word for term matching. On Metro E0 dev200, WER was 14.8% with *join* vs 9.6% with *split*. The old rule is kept as the sensitivity profile `ARZEN_JOIN_CLITICS`.

Changing normalisation changes everyone's numbers. Agree on it as a team, bump `POLICY_VERSION`, run `python evaluation/test_metrics.py`, and re-score both arms.

---

## Status (update as you go)

| Item | Status |
|---|---|
| Dataset splits verified (3,344 / 1,402 / 1,470) | done |
| Shared dev200 manifest (seed 42) | done: `manifests/dev200_seed42.tsv` |
| Normalisation | v1.1 provisional; `*` audit pending |
| Metrics + bootstrap | done; 7 hand-worked tests pass (code check, not ASR results) |
| CTC E0 (Metro greedy, dev200) | done: WER 9.64% [7.46, 12.67], CER 4.66% [3.25, 6.57], CIs by recording → `results/ctc/E0_greedy_dev200.json` |
| Technical-term lexicon (train only) | **next**, needed for term metrics and E1–E3 |
| CTC hotword decoding on real Metro logits | not started (BPE ↔ whole-word mapping untested) |
| Whisper dev200 runs | to redo (earlier runs looped, WER unreliable) |
| Test-split run | locked |

Earlier numbers in `docs/` (e.g. 23.3% WER on 20 dev utterances) come from a different, unknown sample and the old normalisation. Don't compare them with the table above.

---

## Git conventions

- Commit code, manifests, small result JSONs and docs. **Never** commit audio, logits, model weights or `outputs/` (`.gitignore` blocks them).
- Changes to `evaluation/` affect everyone: tell the team and run the tests first.
- Write clear commit messages: what changed and why.

---

## Citation

Hamed, I., Vu, N. T., & Abdennadher, S. (2020). *ArzEn: A Speech Corpus for Code-Switched Egyptian Arabic–English.* LREC 2020. The corpus is licensed CC BY-SA 4.0.

Metro-ASR Small: `mohammedaly22/Metro-ASR-Small`, revision `7eec4c6006b36ee014901f67d7caab7e16bad6dd` (MIT).
