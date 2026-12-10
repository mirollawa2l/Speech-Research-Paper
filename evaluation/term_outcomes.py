"""
Per-term outcomes across conditions, for error analysis (any arm).

For every lexicon term that is spoken or output in at least one condition:
how often it is in the references, how often each condition got it right
(bag match per utterance, as in metrics.py), and how often each condition
inserted it where it was not spoken.

  python evaluation/term_outcomes.py --refs manifests/dev_terms_v1.tsv \
      --terms lexicon/terms_rare_v1.txt \
      --hyps E0=../outputs/metro_dev_terms/hyps/E0_beam.tsv E1=../outputs/metro_dev_terms/hyps/E1_w10.tsv \
      --out results/ctc/dev_terms_w10/term_outcomes.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import find_terms, load_terms, read_tsv  # noqa: E402
from normalize import ARZEN_V1, normalize  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refs", required=True, type=Path)
    ap.add_argument("--terms", required=True, type=Path)
    ap.add_argument("--hyps", required=True, nargs="+", help="NAME=path.tsv (column hyp_raw)")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    terms = load_terms(args.terms)
    refs = read_tsv(args.refs)
    conds = [h.split("=", 1) for h in args.hyps]
    hyps = {n: {r["utt_id"]: r["hyp_raw"] for r in read_tsv(Path(p))} for n, p in conds}

    ref_n, ref_utts = Counter(), Counter()
    hit = {n: Counter() for n, _ in conds}
    ins = {n: Counter() for n, _ in conds}
    for r in refs:
        rc = Counter(h[2] for h in find_terms(normalize(r["ref_raw"], ARZEN_V1).split(), terms))
        ref_n.update(rc)
        ref_utts.update(set(rc))
        for n, _ in conds:
            hc = Counter(h[2] for h in find_terms(normalize(hyps[n][r["utt_id"]], ARZEN_V1).split(), terms))
            hit[n].update(rc & hc)
            ins[n].update(hc - rc)

    seen = set(ref_n) | {t for n, _ in conds for t in ins[n]}
    rows = []
    for t in sorted(seen, key=lambda t: (-ref_n[t], " ".join(t))):
        row = {"term": " ".join(t), "ref_count": ref_n[t], "ref_utts": ref_utts[t]}
        for n, _ in conds:
            row[f"{n}_correct"] = hit[n][t]
            row[f"{n}_inserted"] = ins[n][t]
        rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} terms -> {args.out}")
    for n, _ in conds:
        print(f"  {n}: correct {sum(hit[n].values())}/{sum(ref_n.values())}, inserted {sum(ins[n].values())}")


if __name__ == "__main__":
    main()
