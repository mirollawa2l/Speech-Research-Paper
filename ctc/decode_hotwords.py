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


def _init(labels: list[str], cfg: dict) -> None:
    import logging
    logging.getLogger("pyctcdecode").setLevel(logging.ERROR)   # silences the no-kenlm notice
    from pyctcdecode import build_ctcdecoder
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
    ap.add_argument("--model-dir", required=True, type=Path, help="for bpe.model")
    ap.add_argument("--lists", type=Path, help="hotword lists JSON; omit for plain beam search")
    ap.add_argument("--weight", type=float, default=10.0, help="pyctcdecode hotword_weight")
    ap.add_argument("--beam-width", type=int, default=100)
    ap.add_argument("--beam-prune-logp", type=float, default=-10.0)
    ap.add_argument("--token-min-logp", type=float, default=-5.0)
    ap.add_argument("--utts", type=Path, help="optional file of utt_ids to decode (one per line)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    with open(args.run / "utterances.tsv", encoding="utf-8", newline="") as f:
        utts = [r["utt_id"] for r in csv.DictReader(f, delimiter="\t")]
    if args.utts:
        keep = set(args.utts.read_text(encoding="utf-8").split())
        utts = [u for u in utts if u in keep]
    lists = json.loads(args.lists.read_text(encoding="utf-8")) if args.lists else {}
    if lists and (missing := [u for u in utts if u not in lists]):
        raise SystemExit(f"{len(missing)} utterances have no list, e.g. {missing[:3]}")

    cfg = {"weight": args.weight, "beam_width": args.beam_width,
           "beam_prune_logp": args.beam_prune_logp, "token_min_logp": args.token_min_logp}
    jobs = [(u, str(args.run / "logits" / f"{u}.npy"), lists.get(u, [])) for u in utts]
    t0 = time.time()
    with Pool(args.workers, initializer=_init, initargs=(build_labels(args.model_dir), cfg)) as pool:
        hyps = dict(pool.imap(_decode, jobs, chunksize=4))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["utt_id", "hyp_raw"])
        for u in utts:
            w.writerow([u, hyps[u]])
    info = {"run": str(args.run), "lists": str(args.lists) if args.lists else None, "n_utts": len(utts),
            "decoder": "pyctcdecode 0.5.0, no LM, Metro BPE labels with '▁'", **cfg,
            "runtime_s": round(time.time() - t0, 1)}
    args.out.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"{len(utts)} utterances decoded in {info['runtime_s']} s -> {args.out}")


if __name__ == "__main__":
    main()
