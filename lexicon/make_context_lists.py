"""
Per-utterance context lists for E1-E3. Both arms (CTC hotwords, Whisper prompts)
must use these files, so they always receive identical lists.

  E1  full lexicon: every term of the frozen lexicon, the same list for every utterance
  E2  oracle: exactly the lexicon terms in that utterance's reference (upper
      bound; uses the dev reference, allowed only because the lexicon is frozen).
      Empty for control utterances, so E2 = E0 there.
  E3  size-matched irrelevant: as many terms as E2, drawn from the lexicon,
      excluding any term that shares a word with the utterance's reference (so
      a listed term was certainly not spoken). Control utterances (E2 empty)
      get a size drawn from the term group's E2 size distribution, so E3 also
      measures false insertions where nothing technical is said.
      Seeded per utterance (seed + utt_id), so results are reproducible and
      independent of manifest order.

Terms are written in normalised form, sorted alphabetically.

  python lexicon/make_context_lists.py --manifest manifests/dev_terms_v1.tsv \
      --terms lexicon/terms_rare_v1.txt --out-dir lists/dev_terms_v1

Writes E1.json, E2.json, E3.json  ({utt_id: [term, ...]}) and lists_info.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "evaluation")]
from metrics import find_terms, load_terms  # noqa: E402
from normalize import ARZEN_V1, POLICY_VERSION, normalize  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--terms", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    terms = load_terms(args.terms)
    names = [" ".join(t) for t in terms]
    with open(args.manifest, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    e1, e2, e3 = {}, {}, {}
    ref_words = {}
    for r in rows:
        toks = normalize(r["ref_raw"], ARZEN_V1).split()
        ref_words[r["utt_id"]] = set(toks)
        e1[r["utt_id"]] = names
        e2[r["utt_id"]] = sorted({" ".join(h[2]) for h in find_terms(toks, terms)})

    sizes = [len(v) for v in e2.values() if v]
    for r in rows:
        u = r["utt_id"]
        rng = random.Random(f"{args.seed}-{u}")
        k = len(e2[u]) if e2[u] else rng.choice(sizes)
        pool = [n for n, t in zip(names, terms) if not set(t) & ref_words[u]]
        e3[u] = sorted(rng.sample(pool, k))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, d in (("E1", e1), ("E2", e2), ("E3", e3)):
        (args.out_dir / f"{name}.json").write_text(json.dumps(d, ensure_ascii=False, indent=0), encoding="utf-8")

    def size_stats(d):
        c = Counter(len(v) for v in d.values())
        return {"total_terms": sum(len(v) for v in d.values()), "size_counts": dict(sorted(c.items()))}

    info = {"manifest": str(args.manifest), "terms": str(args.terms), "n_lexicon_terms": len(terms),
            "normalisation": POLICY_VERSION, "seed": args.seed, "n_utts": len(rows),
            "E1": {"size": len(names)}, "E2": size_stats(e2), "E3": size_stats(e3)}
    (args.out_dir / "lists_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
