"""
Build the evaluation term lexicon ("rare English terms") from TRAIN transcripts only.

Definition (agreed 2026-12-10). A term is
  * a single English token: after normalisation (evaluation/normalize.py) it
    contains a Latin letter and only Latin letters, digits and ' . % -, OR
  * an English compound that annotators marked with '*' (e.g.
    ال+bachelor*project -> "bachelor project"), taken from the raw transcript,
that occurs in the train transcripts and is RARE in general English:
wordfreq zipf_frequency(term, "en") < --zipf-max (default 4.5, i.e. fewer than
about 32 occurrences per million English words; for a phrase, wordfreq's estimate
is dominated by its rarest word). Transcription tags (hes, hum, laughter, ...) are excluded.

The threshold was fixed by looking at TRAIN candidates only (zipf < 3.5 / 4.0 / 4.5
gives 126 / 282 / 555 single-token types). 4.5 keeps general domain vocabulary
(hardware, programming, robot, biology) at the price of some everyday words.
Proper names (naruto, berlin) are included, since rare names are part of the problem.

No dev or test text is read here. This prevents leakage.

  python lexicon/build_lexicon.py --corpus ../ArzEn_SpeechCorpus_1.0 --out-dir lexicon

Writes:
  terms_rare_v1.txt       the frozen lexicon, one term per line (sorted)
  candidates_train.tsv    every candidate with train counts, zipf, included, reason
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

from wordfreq import zipf_frequency

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "dataset"), str(ROOT / "evaluation")]
from make_manifest import load_utterances  # noqa: E402
from normalize import ARZEN_V1, POLICY_VERSION, normalize  # noqa: E402

TOKEN = re.compile(r"^[a-z0-9'.%-]*[a-z][a-z0-9'.%-]*$")
COMPOUND = re.compile(r"[A-Za-z][\w'-]*(?:\*[A-Za-z][\w'-]*)+")
TAG_WORDS = {"hes", "hum", "laughter", "laugh", "cough", "noise", "breath", "breathing"}
LEXICON_NAME = "terms_rare_v1"


def candidates(transcripts: list[str]) -> tuple[Counter, Counter]:
    """(term -> occurrences, term -> number of utterances containing it)."""
    occ, utts = Counter(), Counter()
    for raw in transcripts:
        found = [w for w in normalize(raw, ARZEN_V1).split() if TOKEN.match(w)]
        for span in COMPOUND.findall(raw):
            t = normalize(span, ARZEN_V1)
            if len(t.split()) > 1:
                found.append(t)
        occ.update(found)
        utts.update(set(found))
    return occ, utts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--zipf-max", type=float, default=4.5)
    ap.add_argument("--min-chars", type=int, default=2)
    args = ap.parse_args()

    train = load_utterances(args.corpus, "train")          # TRAIN ONLY
    occ, utts = candidates([u["ref_raw"] for u in train])

    rows, keep = [], []
    for term in sorted(occ):
        zf = zipf_frequency(term, "en")
        if term in TAG_WORDS:
            ok, why = False, "transcription tag"
        elif len(term.replace(" ", "")) < args.min_chars:
            ok, why = False, f"shorter than {args.min_chars} chars"
        elif zf >= args.zipf_max:
            ok, why = False, f"common (zipf >= {args.zipf_max})"
        else:
            ok, why = True, "rare"
        rows.append({"term": term, "n_words": len(term.split()), "train_count": occ[term],
                     "train_utts": utts[term], "zipf_en": f"{zf:.2f}", "included": int(ok), "reason": why})
        if ok:
            keep.append(term)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    header = (f"# {LEXICON_NAME}: rare English terms from ArzEn TRAIN transcripts only\n"
              f"# rule: English token or '*' compound, wordfreq zipf_en < {args.zipf_max}; "
              f"normalisation {POLICY_VERSION}; built by lexicon/build_lexicon.py\n")
    (args.out_dir / f"{LEXICON_NAME}.txt").write_text(header + "\n".join(keep) + "\n", encoding="utf-8")
    with open(args.out_dir / "candidates_train.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    multi = sum(1 for t in keep if " " in t)
    print(f"train: {len(train)} utterances, {len(rows)} candidate terms")
    print(f"{LEXICON_NAME}: {len(keep)} terms ({len(keep) - multi} single-word, {multi} multi-word), "
          f"{sum(occ[t] for t in keep)} train occurrences")


if __name__ == "__main__":
    main()
