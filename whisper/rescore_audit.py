"""
Independent re-scoring of the Whisper prompting results (E0-E4). CPU only, no model.

Download the notebook's output folder from Drive
(MyDrive/Speech/outputs/whisper_biasing_v1/openai__whisper-large-v3/) and run:

  python whisper/rescore_audit.py --out-dir <that folder> \
      [--conditions E0 E1 E2 E3 E4_k4_rel0 ...] [--report audit_out/]

It reads hyps/<cond>.tsv, lists/<cond>.json, decodes/decodes.jsonl and, if present,
results/summary_conditions.csv (the numbers the notebook reported), then:

1. scores every utterance with the shared metrics.py AND an independent counter, and stops on
   any disagreement;
2. checks that every condition has all 492 utterances (nothing is dropped silently);
3. recomputes loop flags from token counts;
4. writes validation.csv: reported vs recalculated, per condition, with a status column;
5. writes paired comparisons vs E0 (all / term / control) with the recording-level bootstrap CI
   (as the notebook), an utterance-level bootstrap CI (secondary; too narrow when utterances of
   one recording are correlated), an exact recording-level sign-flip p-value and Holm-adjusted p;
6. writes the diagnostics: E2 vs E3 on term utterances, recall split by listed / not listed,
   false insertions split by listed / unlisted, WER on control utterances (collateral damage).

  python whisper/rescore_audit.py --selftest     # synthetic hypotheses, checks the code paths
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "evaluation"), str(ROOT / "whisper")]
import audit_tools as A  # noqa: E402
from metrics import (COUNT_FIELDS, _unit_matrix, _units, bootstrap, corpus_metrics, load_lists,  # noqa: E402
                     load_terms, read_tsv, score_rows)

N_BOOT, SEED = 1000, 0
METRICS = ["wer", "cer", "nonterm_wer", "term_recall", "term_precision", "term_fi_per_1k", "list_fi_per_1k"]
SCALE = {m: (1 if m.endswith("per_1k") else 100) for m in METRICS}
REPORTED_COLS = {"wer": "WER", "cer": "CER", "nonterm_wer": "nonterm_WER", "term_recall": "term_recall",
                 "term_precision": "term_precision", "term_fi_per_1k": "term_FI_per_1k",
                 "list_fi_per_1k": "list_FI_per_1k"}


def read_hyps(path: Path) -> dict[str, str]:
    return {r["utt_id"]: r["hyp_raw"] for r in read_tsv(path)}


def matrix(rows, refs, cluster):
    return _unit_matrix(rows, _units(refs, cluster))


def fmt(x, m):
    return None if x != x else round(SCALE[m] * x, 2)


def analyse(refs, terms, hyps: dict, lists: dict, reported: dict, decodes: dict | None, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    conds = list(hyps)
    assert "E0" in conds, "E0 is required as the baseline"
    uids = [r["utt_id"] for r in refs]
    subsets = {"all": refs, "term": [r for r in refs if r["group"] == "term"],
               "control": [r for r in refs if r["group"] == "control"]}

    # 1-2. completeness + double scoring
    rows, U = {}, {}
    for c in conds:
        missing = [u for u in uids if u not in hyps[c]]
        if missing:
            raise SystemExit(f"{c}: {len(missing)} of {len(uids)} utterances have no output, e.g. {missing[:3]}. "
                             "Finish the run; partial conditions are not scored.")
        empty = sum(not hyps[c][u].strip() for u in uids)
        A.crosscheck(refs, hyps[c], terms, lists.get(c))                     # raises on any disagreement
        for key, rs in subsets.items():
            rows[(c, key)] = score_rows(rs, hyps[c], terms, lists.get(c, {}))
            U[(c, key, "rec")] = matrix(rows[(c, key)], rs, "rec_id")
            U[(c, key, "utt")] = matrix(rows[(c, key)], rs, None)
        print(f"{c}: {len(uids)} utterances, both counters agree, {empty} empty outputs")

    # 3. loop flags from stored token counts
    flags = {}
    if decodes:
        from audit_tools import refresh_flags
        for c in conds:
            recs = [decodes.get((u, c)) for u in uids]
            recs = [refresh_flags(r) for r in recs if r is not None]
            if recs:
                flags[c] = dict(n=len(recs), hit_cap_pct=100 * np.mean([r["hit_cap"] for r in recs]),
                                loop_pct=100 * np.mean([r["loop"] for r in recs]),
                                logged_hit_cap_pct=100 * np.mean([bool(r["hit_cap_as_logged"]) for r in recs]))

    # 4. validation table
    val = []
    for c in conds:
        m = corpus_metrics(U[(c, "all", "rec")])
        for k in METRICS:
            new = fmt(m[k], k)
            old = reported.get(c, {}).get(REPORTED_COLS[k])
            if old is None:
                status, diff = "UNVERIFIABLE (not reported)", None
            else:
                diff = round(new - old, 2) if new is not None else None
                status = "VERIFIED" if diff is not None and abs(diff) <= 0.01 else "INCORRECT"
            val.append(dict(condition=c, metric=k, original=old, recalculated=new, difference=diff, status=status))
    write_csv(out / "validation.csv", val)

    # 5. paired comparisons vs E0
    cmp_rows, pvals = [], {}
    for c in conds:
        if c == "E0":
            continue
        for key in subsets:
            if c == "E2" and key == "control":
                continue                                    # E2 = E0 there by construction
            Ua, Ub = U[("E0", key, "rec")], U[(c, key, "rec")]
            d_rec = bootstrap(Ua, N_BOOT, SEED, Ub)
            d_utt = bootstrap(U[("E0", key, "utt")], N_BOOT, SEED, U[(c, key, "utt")])
            for k in METRICS:
                t = A.signflip_test(Ua, Ub, k)
                row = dict(b=c, a="E0", subset=key, metric=k, diff=fmt(d_rec[k]["value"], k),
                           ci95_recording=[fmt(x, k) for x in d_rec[k]["ci95"]],
                           ci95_utterance=[fmt(x, k) for x in d_utt[k]["ci95"]],
                           p_signflip_recording=round(t["p"], 4))
                cmp_rows.append(row)
                if key in ("all", "term") and k in ("wer", "term_recall", "term_fi_per_1k", "list_fi_per_1k"):
                    pvals[(c, key, k)] = t["p"]
    adj = A.holm(pvals)
    for row in cmp_rows:
        row["p_holm"] = round(adj[(row["b"], row["subset"], row["metric"])], 4) \
            if (row["b"], row["subset"], row["metric"]) in adj else None
    write_csv(out / "paired_vs_E0.csv", cmp_rows)

    # 6. diagnostics
    diag = {"flags_recomputed": flags}
    if "E2" in conds and "E3" in conds:                        # the fair E2 vs E3 contrast: term utterances only
        Ua, Ub = U[("E3", "term", "rec")], U[("E2", "term", "rec")]
        d = bootstrap(Ua, N_BOOT, SEED, Ub)
        diag["E2_minus_E3_term_utts"] = {k: dict(diff=fmt(d[k]["value"], k), ci95=[fmt(x, k) for x in d[k]["ci95"]],
                                                 p=round(A.signflip_test(Ua, Ub, k)["p"], 4))
                                         for k in ("wer", "term_recall", "term_fi_per_1k", "list_fi_per_1k")}
    for c in conds:
        if c in lists:
            diag[f"{c}_recall_by_listing"] = A.recall_by_listing(refs, hyps[c], terms, lists[c])
            diag[f"{c}_fi_breakdown"] = A.fi_breakdown(refs, hyps[c], terms, lists[c])
        mc = corpus_metrics(U[(c, "control", "rec")])
        diag[f"{c}_control_wer"] = fmt(mc["wer"], "wer")
    (out / "diagnostics.json").write_text(json.dumps(diag, indent=2, default=str), encoding="utf-8")
    print(json.dumps(diag, indent=1, default=str)[:4000])
    print("written:", [p.name for p in out.iterdir()])


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def load_reported(path: Path) -> dict:
    if not path.exists():
        return {}
    out = {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out[r["condition"]] = {k: float(v) for k, v in r.items() if k in REPORTED_COLS.values() and v not in ("", None)}
    return out


def load_decodes(path: Path, conds, lists_raw) -> dict:
    """(utt_id, condition) -> cached record, matched by the exact prompt text, as the notebook does."""
    if not path.exists():
        return {}
    by_prompt = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        by_prompt[(r["utt_id"], r.get("prompt_text"))] = r
    out = {}
    for c in conds:
        for u, terms in lists_raw.get(c, {}).items():
            pt = ", ".join(terms) if terms else None
            if (u, pt) in by_prompt:
                out[(u, c)] = by_prompt[(u, pt)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, help="the notebook's checkpoint output folder (from Drive)")
    ap.add_argument("--conditions", nargs="*")
    ap.add_argument("--refs", type=Path, default=ROOT / "manifests" / "dev_terms_v1.tsv")
    ap.add_argument("--terms", type=Path, default=ROOT / "lexicon" / "terms_rare_v1.txt")
    ap.add_argument("--report", type=Path, default=Path("audit_out"))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    refs, terms = read_tsv(a.refs), load_terms(a.terms)

    if a.selftest:
        rng = random.Random(0)
        vocab = [w for r in refs for w in r["ref_raw"].split()]
        def noisy(s, p):
            return " ".join(rng.choice(vocab) if rng.random() < p else w for w in s.split())
        lists_raw = {c: json.loads((ROOT / "lists/dev_terms_v1" / f"{c}.json").read_text(encoding="utf-8")) for c in ("E2", "E3")}
        hyps = {"E0": {r["utt_id"]: noisy(r["ref_raw"], .5) for r in refs}}
        hyps["E2"] = {r["utt_id"]: noisy(r["ref_raw"], .45) for r in refs}
        hyps["E3"] = {u: h + (" " + lists_raw["E3"][u][0] if rng.random() < .1 else "") for u, h in hyps["E0"].items()}
        lists = {c: load_lists(ROOT / "lists/dev_terms_v1" / f"{c}.json") for c in ("E2", "E3")}
        analyse(refs, terms, hyps, lists, {}, None, a.report)
        return

    conds = a.conditions or sorted(p.stem for p in (a.out_dir / "hyps").glob("*.tsv"))
    hyps = {c: read_hyps(a.out_dir / "hyps" / f"{c}.tsv") for c in conds}
    lists, lists_raw = {}, {"E0": {r["utt_id"]: [] for r in refs}}
    for c in conds:
        p = a.out_dir / "lists" / f"{c}.json"
        if p.exists():
            lists[c] = load_lists(p)
            lists_raw[c] = json.loads(p.read_text(encoding="utf-8"))
    reported = load_reported(a.out_dir / "results" / "summary_conditions.csv")
    decodes = load_decodes(a.out_dir / "decodes" / "decodes.jsonl", conds, lists_raw)
    analyse(refs, terms, hyps, lists, reported, decodes, a.report)


if __name__ == "__main__":
    main()
