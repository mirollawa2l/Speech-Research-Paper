"""
CTC arm: beam-search decoding of SAVED Metro log-probs, optionally with
per-utterance hotwords (contextual biasing). CPU only; no model needed.

Decoder: pyctcdecode 0.5.0, no language model (no KenLM). Labels are built the
same way as metro_asr.model.decoder.CTCBeamSearchDecoder: model-id order,
id 0 blank -> "", 1 unk -> "⁇", 2 pad -> "⁈", ids >= 3 -> the raw SentencePiece
piece WITH its leading "▁". pyctcdecode detects the "▁" pieces as a BPE
vocabulary and merges them into whole words, so whole-word (and multi-word)
hotwords can be matched against Metro's subword output.

Hotwords come from a lists JSON ({utt_id: [term, ...]}, e.g. lists/dev_terms_v1/E2.json).
With no --lists the decoder runs plain beam search (the E0-beam reference).

  python ctc/decode_hotwords.py --run ../outputs/metro_dev_terms \
      --model-dir ../models/metro-small --lists lists/dev_terms_v1/E2.json \
      --weight 10 --out ../outputs/metro_dev_terms/hyps/E2_w10.tsv

Output TSV: utt_id, hyp_raw (+ a .json with the exact settings next to it).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

_DECODER = None
_CFG: dict = {}


def build_labels(model_dir: Path) -> list[str]:
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=str(model_dir / "bpe.model"))
    labels, seen = [], set()
    for i in range(sp.GetPieceSize() + 3):
        tok = {0: "", 1: "⁇", 2: "⁈"}.get(i) if i < 3 else sp.IdToPiece(i - 3)
        if tok in seen and tok != "":
            tok = f"<dup_{i}>"
        seen.add(tok)
        labels.append(tok)
    return labels


def expand(term: str, case_variants: bool, al_variants: bool) -> list[str]:
    """Spellings of one listed term that the decoder should boost (default: the term only)."""
    forms = [term]
    if case_variants:
        forms += [term.capitalize(), term.title(), term.upper()]
    if al_variants:
        forms += ["ال" + f for f in forms]
    return list(dict.fromkeys(forms))


class _WordMatcher:
    """Same matches as pyctcdecode's whole-word regex, by set lookup (the regex is very slow on long lists)."""

    def __init__(self, words: set[str]) -> None:
        self.words = words

    def findall(self, text: str) -> list[str]:
        return [w for w in text.split() if w in self.words]


def _fast_hotwords() -> None:
    """Replace only HOW pyctcdecode finds listed words; scores are unchanged. Also reuse the scorer of a repeated list."""
    from pyctcdecode import decoder as d
    from pygtrie import CharTrie
    cache: dict = {}

    class FastScorer(d.HotwordScorer):
        @classmethod
        def build_scorer(cls, hotwords=None, weight=10.0):
            words = tuple(u for h in (hotwords or []) for u in h.split())
            if (words, weight) not in cache:
                cache.clear()
                cache[words, weight] = cls(_WordMatcher(set(words)), CharTrie.fromkeys(sorted(words, key=len)), weight)
            return cache[words, weight]

    d.HotwordScorer = FastScorer


def _init(labels: list[str], cfg: dict) -> None:
    import logging
    logging.getLogger("pyctcdecode").setLevel(logging.ERROR)   # silences the no-kenlm notice
    from pyctcdecode import build_ctcdecoder
    _fast_hotwords()
    global _DECODER, _CFG
    _DECODER = build_ctcdecoder(labels=labels)
    _CFG = cfg


def _decode(job: tuple[str, str, list[str]]) -> tuple[str, str]:
    utt, path, hotwords = job
    lp = np.load(path).astype(np.float32)
    text = _DECODER.decode(
        lp,
        beam_width=_CFG["beam_width"],
        beam_prune_logp=_CFG["beam_prune_logp"],
        token_min_logp=_CFG["token_min_logp"],
        hotwords=hotwords or None,
        hotword_weight=_CFG["weight"],
    )
    return utt, text.strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path, help="dump_metro_logits.py output folder")
    ap.add_argument("--model-dir", type=Path, help="Metro: folder with bpe.model")
    ap.add_argument("--labels", type=Path, help="other models: labels.json written by their dump script")
    ap.add_argument("--case-variants", action="store_true",
                    help="also boost Capitalised / Title / UPPER forms (models that output capitals)")
    ap.add_argument("--al-variants", action="store_true",
                    help="also boost each form with the article joined, e.g. الhobbies")
    ap.add_argument("--lists", type=Path, help="hotword lists JSON; omit for plain beam search")
    ap.add_argument("--weight", type=float, default=10.0, help="pyctcdecode hotword_weight")
    ap.add_argument("--beam-width", type=int, default=100)
    ap.add_argument("--beam-prune-logp", type=float, default=-10.0)
    ap.add_argument("--token-min-logp", type=float, default=-5.0)
    ap.add_argument("--utts", type=Path, help="optional file of utt_ids to decode (one per line)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if (args.model_dir is None) == (args.labels is None):
        ap.error("give exactly one of --model-dir (Metro) or --labels")

    with open(args.run / "utterances.tsv", encoding="utf-8", newline="") as f:
        utts = [r["utt_id"] for r in csv.DictReader(f, delimiter="\t")]
    if args.utts:
        keep = set(args.utts.read_text(encoding="utf-8").split())
        utts = [u for u in utts if u in keep]
    lists = json.loads(args.lists.read_text(encoding="utf-8")) if args.lists else {}
    if lists and (missing := [u for u in utts if u not in lists]):
        raise SystemExit(f"{len(missing)} utterances have no list, e.g. {missing[:3]}")

    lists = {u: [f for t in ts for f in expand(t, args.case_variants, args.al_variants)] for u, ts in lists.items()}
    labels = json.loads(args.labels.read_text(encoding="utf-8")) if args.labels else build_labels(args.model_dir)

    cfg = {"weight": args.weight, "beam_width": args.beam_width,
           "beam_prune_logp": args.beam_prune_logp, "token_min_logp": args.token_min_logp}
    jobs = [(u, str(args.run / "logits" / f"{u}.npy"), lists.get(u, [])) for u in utts]
    t0 = time.time()
    with Pool(args.workers, initializer=_init, initargs=(labels, cfg)) as pool:
        hyps = dict(pool.imap(_decode, jobs, chunksize=4))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["utt_id", "hyp_raw"])
        for u in utts:
            w.writerow([u, hyps[u]])
    info = {"run": str(args.run), "lists": str(args.lists) if args.lists else None, "n_utts": len(utts),
            "decoder": "pyctcdecode 0.5.0, no LM, BPE labels with '▁'",
            "labels": str(args.labels or args.model_dir), "case_variants": args.case_variants,
            "al_variants": args.al_variants, **cfg,
            "runtime_s": round(time.time() - t0, 1)}
    args.out.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"{len(utts)} utterances decoded in {info['runtime_s']} s -> {args.out}")


if __name__ == "__main__":
    main()
