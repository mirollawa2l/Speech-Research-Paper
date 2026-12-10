"""
Collect metrics.py output JSONs into flat CSV tables for the paper.
Works for any arm. Re-run after re-scoring instead of copying numbers by hand.

  python evaluation/collect_results.py --glob "results/ctc/dev_terms_w10/E?_*_*.json" \
      --out results/ctc/dev_terms_w10/summary.csv

score JSONs   -> one row per file: condition, metric, value, ci_low, ci_high, n_utts, ...
compare JSONs -> the same, with kind=difference (B - A)
Percent-type metrics are written as fractions (0.0868 = 8.68%), as in the JSONs.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--glob", required=True, help="pattern of metrics.py JSON files")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    rows = []
    for path in sorted(glob.glob(args.glob)):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if "metrics" in d:
            kind, res = "score", d["metrics"]
        elif "difference_b_minus_a" in d:
            kind, res = "difference", d["difference_b_minus_a"]
        else:
            continue
        meta, tot = d.get("meta", {}), d.get("totals", {})
        for metric, v in res.items():
            rows.append({
                "file": Path(path).stem, "kind": kind, "metric": metric,
                "value": v["value"], "ci_low": v["ci95"][0], "ci_high": v["ci95"][1],
                "n_utts": meta.get("n_utts"), "bootstrap_unit": meta.get("unit"),
                "ref_words": tot.get("ref_words"), "term_ref": tot.get("term_ref"),
                "normalisation": meta.get("normalisation"), "lists": meta.get("lists_file"),
            })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows from {len({r['file'] for r in rows})} files -> {args.out}")


if __name__ == "__main__":
    main()
