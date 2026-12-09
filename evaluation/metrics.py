"""
Evaluation metrics for the contextual-biasing experiments (any model, any arm).

References and hypotheses are both passed through
evaluation/normalize.py normalize() (ARZEN_V1) before anything is counted.

Per utterance we store COUNTS, never ratios, so that corpus metrics are
ratios of summed counts and bootstrap resamples are exact:

  WER            (S + D + I) / reference words          word-level Levenshtein
  CER            char edit distance / reference chars   spaces count as chars (as jiwer)
  English tokens precision / recall                      token = contains a Latin letter;
                                                         bag-of-tokens match per utterance
  Term precision / recall                                over the fixed evaluation term set
                                                         (--terms); bag match per utterance
  Term false insertions per 1,000 ref words              hyp occurrences of an evaluation term
                                                         beyond its count in the reference
  List false insertions per 1,000 ref words              same, but for the terms in that
                                                         utterance's context list (--lists);
                                                         "listed terms that were not spoken"
  Non-term WER                                           WER after deleting every term
                                                         occurrence (evaluation terms + that
                                                         utterance's list) from ref AND hyp

Terms may be multi-word. They are normalised like the text and matched as
whole-token sequences, longest first, left to right, without overlap.
Bag matching ignores word order inside an utterance: a term counts as
recognised if it appears in the hypothesis of the same utterance.

Bootstrap: percentile 95% CIs from resampling utterances (default) or whole
recordings (--cluster rec_id, i.e. speaker/session-level), with a fixed seed.
`compare` does a PAIRED bootstrap of system B minus system A on the same units.

  python evaluation/metrics.py score --refs ../outputs/metro_dev200/utterances.tsv \
      --hyps ../outputs/metro_dev200/utterances.tsv --hyp-col hyp_greedy_raw \
      [--terms lexicon.txt] [--lists e1_lists.json] --out ../outputs/metro_dev200/E0
  python evaluation/metrics.py compare --refs R.tsv --a A.tsv --b B.tsv [--terms ...] [--lists-a ...] [--lists-b ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize import ARZEN_V1, POLICY_VERSION, normalize  # noqa: E402

_LATIN = re.compile(r"[a-z]")

COUNT_FIELDS = [
    "ref_words", "word_errors", "ref_chars", "char_errors",
    "eng_ref", "eng_hyp", "eng_tp",
    "term_ref", "term_hyp", "term_tp", "term_fi",
    "list_ref", "list_hyp", "list_fi",
    "nonterm_ref_words", "nonterm_errors",
]


# ----------------------------------------------------------------- terms
def load_terms(path: Path | None) -> list[tuple[str, ...]]:
    """One term per line (# comments allowed). Returns normalised token tuples."""
    if path is None:
        return []
    out = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        t = tuple(normalize(line, ARZEN_V1).split())
        if t:
            out.add(t)
    return sorted(out)


def load_lists(path: Path | None) -> dict[str, list[tuple[str, ...]]]:
    """JSON {utt_id: [term, ...]} -> normalised token tuples."""
    if path is None:
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {u: sorted({tuple(normalize(t, ARZEN_V1).split()) for t in ts} - {()})
            for u, ts in raw.items()}


def find_terms(tokens: list[str], terms: list[tuple[str, ...]]) -> list[tuple[int, int, tuple]]:
    """Non-overlapping occurrences (start, end, term), longest term first at each position."""
    if not terms:
        return []
    by_first: dict[str, list[tuple[str, ...]]] = {}
    for t in terms:
        by_first.setdefault(t[0], []).append(t)
    for v in by_first.values():
        v.sort(key=len, reverse=True)
    hits, i = [], 0
    while i < len(tokens):
        for t in by_first.get(tokens[i], ()):
            if tuple(tokens[i:i + len(t)]) == t:
                hits.append((i, i + len(t), t))
                i += len(t)
                break
        else:
            i += 1
    return hits


def _bag(hits) -> Counter:
    return Counter(h[2] for h in hits)


# ------------------------------------------------------------- per utterance
def utterance_counts(ref_raw: str, hyp_raw: str,
                     terms: list[tuple[str, ...]],
                     ctx: list[tuple[str, ...]] | None = None) -> dict:
    ref = normalize(ref_raw, ARZEN_V1)
    hyp = normalize(hyp_raw, ARZEN_V1)
    r, h = ref.split(), hyp.split()
    c = dict.fromkeys(COUNT_FIELDS, 0)
    c["ref_words"] = len(r)
    c["word_errors"] = Levenshtein.distance(r, h)
    c["ref_chars"] = len(ref)
    c["char_errors"] = Levenshtein.distance(ref, hyp)

    er = Counter(w for w in r if _LATIN.search(w))
    eh = Counter(w for w in h if _LATIN.search(w))
    c["eng_ref"], c["eng_hyp"] = sum(er.values()), sum(eh.values())
    c["eng_tp"] = sum((er & eh).values())

    rt, ht = _bag(find_terms(r, terms)), _bag(find_terms(h, terms))
    c["term_ref"], c["term_hyp"] = sum(rt.values()), sum(ht.values())
    c["term_tp"] = sum((rt & ht).values())
    c["term_fi"] = sum((ht - rt).values())

    ctx = ctx or []
    rl, hl = _bag(find_terms(r, ctx)), _bag(find_terms(h, ctx))
    c["list_ref"], c["list_hyp"] = sum(rl.values()), sum(hl.values())
    c["list_fi"] = sum((hl - rl).values())

    mask_terms = sorted(set(terms) | set(ctx))
    r_nt = _drop(r, find_terms(r, mask_terms))
    h_nt = _drop(h, find_terms(h, mask_terms))
    c["nonterm_ref_words"] = len(r_nt)
    c["nonterm_errors"] = Levenshtein.distance(r_nt, h_nt)
    return {"ref_norm": ref, "hyp_norm": hyp, **c}


def _drop(tokens: list[str], hits) -> list[str]:
    covered = {i for s, e, _ in hits for i in range(s, e)}
    return [w for i, w in enumerate(tokens) if i not in covered]


# ------------------------------------------------------------ corpus metrics
def _ratio(a: float, b: float) -> float:
    return a / b if b else float("nan")


def corpus_metrics(C: np.ndarray) -> dict:
    """C: (n_units, len(COUNT_FIELDS)) summed counts -> metric dict."""
    s = dict(zip(COUNT_FIELDS, C.sum(axis=0)))
    return {
        "wer": _ratio(s["word_errors"], s["ref_words"]),
        "cer": _ratio(s["char_errors"], s["ref_chars"]),
        "eng_precision": _ratio(s["eng_tp"], s["eng_hyp"]),
        "eng_recall": _ratio(s["eng_tp"], s["eng_ref"]),
        "term_precision": _ratio(s["term_tp"], s["term_hyp"]),
        "term_recall": _ratio(s["term_tp"], s["term_ref"]),
        "term_fi_per_1k": _ratio(1000 * s["term_fi"], s["ref_words"]),
        "list_fi_per_1k": _ratio(1000 * s["list_fi"], s["ref_words"]),
        "nonterm_wer": _ratio(s["nonterm_errors"], s["nonterm_ref_words"]),
    }


def _units(rows: list[dict], cluster: str | None) -> list[list[int]]:
    if not cluster:
        return [[i] for i in range(len(rows))]
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        groups.setdefault(r[cluster], []).append(i)
    return list(groups.values())


def _unit_matrix(counts: list[dict], units: list[list[int]]) -> np.ndarray:
    M = np.array([[c[f] for f in COUNT_FIELDS] for c in counts], dtype=np.float64)
    return np.stack([M[u].sum(axis=0) for u in units])


def bootstrap(U: np.ndarray, n_boot: int, seed: int, U_b: np.ndarray | None = None) -> dict:
    """Percentile 95% CIs. With U_b: paired CIs of metric(B) - metric(A)."""
    rng = np.random.default_rng(seed)
    point = corpus_metrics(U) if U_b is None else _diff(corpus_metrics(U_b), corpus_metrics(U))
    samples = {k: [] for k in point}
    n = len(U)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        m = corpus_metrics(U[idx]) if U_b is None else _diff(corpus_metrics(U_b[idx]), corpus_metrics(U[idx]))
        for k, v in m.items():
            samples[k].append(v)
    out = {}
    for k, v in point.items():
        arr = np.array(samples[k], dtype=float)
        arr = arr[~np.isnan(arr)]
        lo, hi = (np.percentile(arr, [2.5, 97.5]) if len(arr) else (float("nan"),) * 2)
        out[k] = {"value": v, "ci95": [float(lo), float(hi)]}
    return out


def _diff(b: dict, a: dict) -> dict:
    return {k: b[k] - a[k] for k in a}


# --------------------------------------------------------------------- I/O
def read_tsv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def score_rows(refs: list[dict], hyps: dict[str, str], terms, lists) -> list[dict]:
    missing = [r["utt_id"] for r in refs if r["utt_id"] not in hyps]
    if missing:
        sys.exit(f"{len(missing)} reference utterances have no hypothesis, e.g. {missing[:5]}")
    return [{"utt_id": r["utt_id"], "rec_id": r.get("rec_id", ""),
             **utterance_counts(r["ref_raw"], hyps[r["utt_id"]], terms, lists.get(r["utt_id"]))}
            for r in refs]


def _hyps(path: Path, col: str) -> dict[str, str]:
    return {r["utt_id"]: r[col] or "" for r in read_tsv(path)}


def _print(res: dict, title: str) -> None:
    print(title)
    for k, v in res.items():
        lo, hi = v["ci95"]
        print(f"  {k:16s} {v['value']:9.4f}   [{lo:.4f}, {hi:.4f}]")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--refs", required=True, type=Path, help="TSV with utt_id, rec_id, ref_raw")
    common.add_argument("--terms", type=Path, help="evaluation term set, one per line")
    common.add_argument("--cluster", default=None, help="bootstrap unit column, e.g. rec_id")
    common.add_argument("--n-boot", type=int, default=1000)
    common.add_argument("--seed", type=int, default=0)

    s = sub.add_parser("score", parents=[common])
    s.add_argument("--hyps", required=True, type=Path)
    s.add_argument("--hyp-col", default="hyp_raw")
    s.add_argument("--lists", type=Path, help="JSON {utt_id: [terms]} context lists")
    s.add_argument("--out", type=Path, help="output prefix: writes <out>.json and <out>_utts.tsv")

    c = sub.add_parser("compare", parents=[common])
    c.add_argument("--a", required=True, type=Path)
    c.add_argument("--b", required=True, type=Path)
    c.add_argument("--a-col", default="hyp_raw")
    c.add_argument("--b-col", default="hyp_raw")
    c.add_argument("--lists-a", type=Path)
    c.add_argument("--lists-b", type=Path)
    c.add_argument("--out", type=Path, help="writes <out>.json")
    args = ap.parse_args()

    refs = read_tsv(args.refs)
    terms = load_terms(args.terms)
    units = _units(refs, args.cluster)
    meta = {"normalisation": POLICY_VERSION, "n_utts": len(refs), "n_units": len(units),
            "unit": args.cluster or "utterance", "n_boot": args.n_boot, "seed": args.seed,
            "n_eval_terms": len(terms), "terms_file": str(args.terms) if args.terms else None}

    if args.cmd == "score":
        lists = load_lists(args.lists)
        rows = score_rows(refs, _hyps(args.hyps, args.hyp_col), terms, lists)
        res = bootstrap(_unit_matrix(rows, units), args.n_boot, args.seed)
        totals = {f: int(sum(r[f] for r in rows)) for f in COUNT_FIELDS}
        _print(res, f"{args.hyps.name}:{args.hyp_col}  n={len(refs)} utts, {totals['ref_words']} ref words, "
                    f"{len(terms)} eval terms, {totals['term_ref']} term occurrences in refs")
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            meta.update(hyps=str(args.hyps), hyp_col=args.hyp_col,
                        lists_file=str(args.lists) if args.lists else None)
            Path(f"{args.out}.json").write_text(json.dumps(
                {"meta": meta, "totals": totals, "metrics": res}, indent=2, ensure_ascii=False), encoding="utf-8")
            with open(f"{args.out}_utts.tsv", "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
                w.writeheader()
                w.writerows(rows)
    else:
        ra = score_rows(refs, _hyps(args.a, args.a_col), terms, load_lists(args.lists_a))
        rb = score_rows(refs, _hyps(args.b, args.b_col), terms, load_lists(args.lists_b))
        res = bootstrap(_unit_matrix(ra, units), args.n_boot, args.seed, _unit_matrix(rb, units))
        _print(res, f"B - A  (B={args.b.name}:{args.b_col}, A={args.a.name}:{args.a_col}); "
                    f"CI excluding 0 = difference unlikely to be resampling noise")
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            Path(f"{args.out}.json").write_text(json.dumps(
                {"meta": meta, "difference_b_minus_a": res}, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
