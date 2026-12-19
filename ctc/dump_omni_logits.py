"""
CTC arm, candidate replacement model: run Meta Omnilingual ASR (wav2vec2 CTC,
300M or 1B) once on the utterances of a manifest and save frame-level
log-probabilities plus a greedy transcript, in the same layout as
dump_mms_logits.py. Needs fairseq2, so run it on Linux (WSL Ubuntu).

Preprocessing matches omnilingual_asr's own pipeline: 16 kHz mono waveform,
layer_norm over the whole utterance (zero mean, unit variance); no language
code (the CTC models ignore it). One utterance at a time, no padding.

The vocabulary has 9,812 characters covering many scripts. The greedy
transcript uses the full vocabulary. Saved log-probs are normalised over the
full vocabulary, but only the columns listed in labels.json (blank, space,
Arabic, a-z, digits, basic punctuation) are stored, to keep files small. The
share of frames whose best token lies outside them is reported.

  python ctc/dump_omni_logits.py --corpus ../ArzEn_SpeechCorpus_1.0 \
      --manifest manifests/dev_terms_v1.tsv --model omniASR_CTC_300M \
      --out ../outputs/omni300m_dev_terms

Writes to --out:
  logits/{utt_id}.npy   (frames, len(labels)) natural-log softmax, float16
  labels.json           CTC labels by column (column 0 = blank -> "")
  utterances.tsv        manifest columns + frames + hyp_greedy_raw
  run_info.json         model, dtype, runtime, share of frames outside labels
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dataset"))
from make_manifest import FIELDS, cut_clips, read_manifest  # noqa: E402

BLANK = 0  # fairseq2 CTC uses index 0 (<s>) as blank
KEEP = re.compile(r"[a-z0-9 .,?!'%\-\u0600-\u06ff]")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--model", default="omniASR_CTC_300M", help="omnilingual-asr model card name")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"], help="model weights dtype")
    ap.add_argument("--limit", type=int, help="only the first N utterances (smoke test)")
    args = ap.parse_args()

    from fairseq2.data.tokenizers.hub import load_tokenizer
    from fairseq2.models.hub import load_model
    from fairseq2.nn.batch_layout import BatchLayout

    utts = read_manifest(args.manifest, args.corpus)[: args.limit]
    print(f"{args.manifest}: {len(utts)} utterances", flush=True)
    dev, dtype = torch.device("cuda"), getattr(torch, args.dtype)
    model = load_model(args.model, device=dev, dtype=dtype, mmap=True).eval()  # mmap: low RAM
    tokenizer = load_tokenizer(args.model)
    decode = tokenizer.create_decoder(skip_special_tokens=True)
    size = tokenizer.vocab_info.size
    pieces = [tokenizer._model.index_to_token(i) for i in range(size)]
    cols = [BLANK] + [i for i, p in enumerate(pieces) if len(p) == 1 and KEEP.fullmatch(p)]
    labels = [""] + [pieces[i] for i in cols[1:]]

    logit_dir = args.out / "logits"
    logit_dir.mkdir(parents=True, exist_ok=True)
    (args.out / "labels.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
    keep = torch.zeros(size, dtype=torch.bool)
    keep[cols] = True
    rows, outside, frames, t0 = [], 0, 0, time.time()
    for i, (u, clip) in enumerate(cut_clips(utts), 1):
        x = torch.from_numpy(clip.copy())
        x = torch.nn.functional.layer_norm(x, x.shape).unsqueeze(0).to(dev, dtype)
        with torch.inference_mode():
            logits, _ = model(x, BatchLayout(x.shape, seq_lens=[x.shape[1]], device=dev))
        lp = torch.log_softmax(logits[0].float(), dim=-1).cpu()
        if lp.shape[1] != size:
            sys.exit(f"head size {lp.shape[1]} != vocab {size}")
        ids = lp.argmax(-1)
        outside += int((~keep[ids]).sum())
        frames += len(ids)
        np.save(logit_dir / f"{u['utt_id']}.npy", lp[:, cols].numpy().astype(np.float16))
        hyp = decode(torch.unique_consecutive(ids)).strip()
        rows.append({**{k: u[k] for k in FIELDS}, "frames": len(ids), "hyp_greedy_raw": hyp})
        if i % 50 == 0 or i == len(utts):
            print(f"  {i}/{len(utts)}  {time.time() - t0:.0f}s", flush=True)

    with open(args.out / "utterances.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    info = {
        "model": args.model, "manifest": str(args.manifest), "n_utts": len(rows),
        "total_audio_s": round(sum(r["dur"] for r in rows), 2), "vocab_size": size, "blank_id": BLANK,
        "stored_columns": len(cols), "frames": frames,
        "frames_best_token_not_stored": outside,
        "preprocessing": f"layer_norm waveform, batch size 1, {args.dtype} weights",
        "torch": torch.__version__, "python": platform.python_version(),
        "runtime_s": round(time.time() - t0, 1),
    }
    (args.out / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
