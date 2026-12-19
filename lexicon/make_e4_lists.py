"""
E4 context lists (list size x relevance), shared by both arms.

Port of section 10 of whisper/Whisper_Contextual_Biasing_Experiments.ipynb, with the
same rules and seeds, so both arms get identical lists. For utterance u in recording R:
  relevant    u's own spoken terms first, then other lexicon terms spoken in R (seeded order)
  irrelevant  lexicon terms not spoken in R and sharing no word with u's reference (seeded)
  n_relevant  round-half-up(rho * k), at least 1 when rho > 0
A cell is written only if every utterance can fill it exactly.

Extra cells for a pure list-size effect (E4own_k*): all of u's own terms, filled up to k
with irrelevant terms. The spoken terms are always listed and only the filler grows.

Uses dev references, like E2: oracle conditions, not a realistic system.

  python lexicon/make_e4_lists.py --out-dir lists/dev_terms_v1
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "evaluation")]
from metrics import load_terms  # noqa: E402
from normalize import ARZEN_V1, normalize  # noqa: E402

SIZES, RHOS, SEED = [4, 8, 16, 32, 64], [0.0, 0.25, 1.0], 42
EXTRA_SIZES = [4, 16, 64, 128, 256, 500]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=ROOT / "manifests/dev_terms_v1.tsv")
    ap.add_argument("--terms", type=Path, default=ROOT / "lexicon/terms_rare_v1.txt")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "lists/dev_terms_v1")
    args = ap.parse_args()

    names = [" ".join(t) for t in load_terms(args.terms)]
    words = {t: set(t.split()) for t in names}
    e2 = json.loads((args.out_dir / "E2.json").read_text(encoding="utf-8"))
    with open(args.manifest, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    session = collections.defaultdict(set)
    for r in rows:
        session[r["rec_id"]] |= set(e2[r["utt_id"]])

    own, rel, irr = {}, {}, {}
    for r in rows:
        u, sess = r["utt_id"], session[r["rec_id"]]
        ref = set(normalize(r["ref_raw"], ARZEN_V1).split())
        rng = random.Random(f"{SEED}-{u}-E4-relevant")
        own[u] = list(e2[u])
        rng.shuffle(own[u])
        other = sorted(sess - set(own[u]))
        rng.shuffle(other)
        rel[u] = own[u] + other
        irr[u] = [t for t in names if t not in sess and not words[t] & ref]
        random.Random(f"{SEED}-{u}-E4-irrelevant").shuffle(irr[u])

    cells, dropped = {}, {}
    plan = [(f"E4_k{k}_rel{round(p * 100)}", k, p) for k in SIZES for p in RHOS]
    plan += [(f"E4own_k{k}", k, None) for k in EXTRA_SIZES]
    for name, k, p in plan:
        lists = {}
        for u in own:
            n = len(own[u]) if p is None else (0 if p == 0 else max(1, math.floor(p * k + 0.5)))
            if n <= len(rel[u]) and k - n <= len(irr[u]):
                lists[u] = sorted(rel[u][:n] + irr[u][:k - n])
        if len(lists) < len(own):
            dropped[name] = f"{len(own) - len(lists)} utterances cannot fill the list"
            continue
        cells[name] = {"k": k, "relevance": p, "own_terms_listed": sum(len(set(own[u]) & set(lists[u])) for u in own)}
        (args.out_dir / f"{name}.json").write_text(json.dumps(lists, ensure_ascii=False, indent=0), encoding="utf-8")
    info = {"seed": SEED, "n_utts": len(own), "own_terms_total": sum(map(len, own.values())),
            "min_session_terms": min(map(len, session.values())), "cells": cells, "dropped": dropped}
    (args.out_dir / "E4_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
