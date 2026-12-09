"""
Step 1 check for a dump_metro_logits.py output folder.

1. Re-decodes greedy CTC from the SAVED log-probs and checks it matches the
   transcript produced live from the model (tests the stored dtype).
2. Corpus WER / CER of the greedy (E0) transcripts, with references and
   hypotheses both passed through common_normalize_proposed.normalize
   (ARZEN_V1), plus raw (unnormalised) numbers for comparison.

This is a sanity check, not the final metrics script (no term metrics or CIs).

  python ctc/check_step1.py --run ../outputs/metro_dev200 --model-dir ../models/metro-small
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import jiwer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common_normalize_proposed import ARZEN_V1, POLICY_VERSION, normalize  # noqa: E402


def greedy_ids(lp: np.ndarray, blank: int = 0) -> list[int]:
    out, prev = [], -1
    for t in lp.argmax(axis=1):
        t = int(t)
        if t != blank and t != prev:
            out.append(t)
        prev = t
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--model-dir", required=True, type=Path)
    args = ap.parse_args()

    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=str(args.model_dir / "bpe.model"))

    with open(args.run / "utterances.tsv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    mismatch = []
    for r in rows:
        lp = np.load(args.run / "logits" / f"{r['utt_id']}.npy").astype(np.float32)
        hyp = sp.decode([i - 3 for i in greedy_ids(lp) if i >= 3])
        if hyp != r["hyp_greedy_raw"]:
            mismatch.append(r["utt_id"])
    print(f"saved-logit greedy == live greedy: {len(rows) - len(mismatch)}/{len(rows)}"
          + (f"  mismatches: {mismatch[:10]}" if mismatch else ""))

    refs, hyps, empty = [], [], []
    for r in rows:
        ref = normalize(r["ref_raw"], ARZEN_V1)
        if not ref:
            empty.append(r["utt_id"])
            continue
        refs.append(ref)
        hyps.append(normalize(r["hyp_greedy_raw"], ARZEN_V1))
    n_words = sum(len(x.split()) for x in refs)
    print(f"normalisation {POLICY_VERSION}: {len(refs)} utterances scored, {n_words} reference words; "
          f"{len(empty)} with empty normalised reference skipped {empty}")
    print(f"E0 greedy  WER {jiwer.wer(refs, hyps):.4f}   CER {jiwer.cer(refs, hyps):.4f}   (normalised)")

    raw_r = [r["ref_raw"] for r in rows if r["utt_id"] not in empty]
    raw_h = [r["hyp_greedy_raw"] or " " for r in rows if r["utt_id"] not in empty]
    print(f"           WER {jiwer.wer(raw_r, raw_h):.4f}   CER {jiwer.cer(raw_r, raw_h):.4f}   (raw, no normalisation)")


if __name__ == "__main__":
    main()
