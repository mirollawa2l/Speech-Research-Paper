"""
Build the term-rich dev evaluation set `dev_terms` (shared by both arms).

Allowed only because the lexicon is already frozen (CLAUDE/README leakage rule):
dev references are used here to FIND utterances that contain lexicon terms,
never to build or change the lexicon.

  group "term"     every dev utterance (0.5-30 s) whose normalised reference
                   contains at least one lexicon term
  group "control"  a seeded random sample of term-free dev utterances, the
                   same size as the term group by default. This is where false
                   insertions happen without any spoken term.

  python dataset/make_dev_terms.py --corpus ../ArzEn_SpeechCorpus_1.0 \
      --terms lexicon/terms_rare_v1.txt --out manifests/dev_terms_v1.tsv

Output = the make_manifest.py columns + `group` + `n_terms` (term occurrences in the reference).
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "dataset"), str(ROOT / "evaluation")]
from make_manifest import FIELDS, load_utterances, select  # noqa: E402
from metrics import find_terms, load_terms  # noqa: E402
from normalize import ARZEN_V1, normalize  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, type=Path)
    ap.add_argument("--terms", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-control", type=int, default=-1, help="-1 = same size as the term group")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    terms = load_terms(args.terms)
    dev = select(load_utterances(args.corpus, "dev"), 0, args.seed)        # all, 0.5-30 s
    term_utts, free = [], []
    for u in dev:
        n = len(find_terms(normalize(u["ref_raw"], ARZEN_V1).split(), terms))
        (term_utts if n else free).append({**u, "group": "term" if n else "control", "n_terms": n})

    k = len(term_utts) if args.n_control < 0 else args.n_control
    control = random.Random(args.seed).sample(free, k)
    rows = sorted(term_utts + control, key=lambda u: u["utt_id"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS + ["group", "n_terms"], delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"dev: {len(dev)} utterances; term group {len(term_utts)} "
          f"({sum(u['n_terms'] for u in term_utts)} term occurrences), control {len(control)} "
          f"of {len(free)} term-free (seed {args.seed}); total {len(rows)}, "
          f"{sum(u['dur'] for u in rows) / 60:.1f} min -> {args.out}")


if __name__ == "__main__":
    main()
