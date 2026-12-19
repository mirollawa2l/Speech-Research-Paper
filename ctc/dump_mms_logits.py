"""
CTC arm, candidate replacement model: run facebook/mms-1b-all (wav2vec2 CTC,
Arabic "ara" adapter) once on the utterances of a manifest and save frame-level
log-probabilities plus a greedy transcript, in the same layout as
dump_metro_logits.py, so greedy (E0) and hotword decoding can reuse them.

Why this model: Metro-ASR was trained on data that contains ~83% of ArzEn
dev/test sentences. MMS-1b-all is trained on MMS-lab/FLEURS/CV/etc. (no ArzEn),
and its "ara" character vocabulary contains Latin a-z (except q) as well as
Arabic letters, so it can in principle write English terms.

Preprocessing is the model's own Wav2Vec2FeatureExtractor (zero-mean,
unit-variance raw waveform at 16 kHz), one utterance at a time (no padding).

  python ctc/dump_mms_logits.py --corpus ../ArzEn_SpeechCorpus_1.0 \
      --manifest manifests/dev_terms_v1.tsv --out ../outputs/mms_dev_terms

Writes to --out:
  logits/{utt_id}.npy   (frames, V) natural-log softmax, 50 frames/s
  labels.json           CTC labels by id (pad/blank -> "", "|" -> " ")
  utterances.tsv        manifest columns + frames + hyp_greedy_raw
  run_info.json         model revision, adapter, dtype, runtime
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dataset"))
from make_manifest import FIELDS, cut_clips, read_manifest  # noqa: E402

MMS_REPO = "facebook/mms-1b-all"
MMS_REVISION = "3d33597edbdaaba14a8e858e2c8caa76e3cec0cd"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--lang", default="ara", help="MMS adapter / vocabulary (ara = Arabic)")
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"],
                    help="storage dtype of saved log-probs")
    ap.add_argument("--limit", type=int, help="only the first N utterances (smoke test)")
    args = ap.parse_args()

    from transformers import AutoProcessor, Wav2Vec2ForCTC

    utts = read_manifest(args.manifest, args.corpus)[: args.limit]
    print(f"{args.manifest}: {len(utts)} utterances")
    proc = AutoProcessor.from_pretrained(MMS_REPO, revision=MMS_REVISION, target_lang=args.lang)
    model = Wav2Vec2ForCTC.from_pretrained(
        MMS_REPO, revision=MMS_REVISION, target_lang=args.lang, ignore_mismatched_sizes=True,
        torch_dtype=torch.float16, low_cpu_mem_usage=True).to("cuda").eval()

    vocab = proc.tokenizer.get_vocab()
    labels = [""] * len(vocab)
    for tok, i in vocab.items():
        labels[i] = tok
    blank = proc.tokenizer.pad_token_id
    if blank != 0:
        sys.exit(f"expected pad/blank id 0, got {blank}")
    labels = ["" if i == blank else (" " if t == "|" else t) for i, t in enumerate(labels)]
    if model.config.vocab_size != len(labels):
        sys.exit(f"head size {model.config.vocab_size} != vocab {len(labels)}")

    logit_dir = args.out / "logits"
    logit_dir.mkdir(parents=True, exist_ok=True)
    (args.out / "labels.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
    rows, t0 = [], time.time()
    for i, (u, clip) in enumerate(cut_clips(utts), 1):
        x = proc(clip, sampling_rate=16000, return_tensors="pt").input_values.to("cuda", torch.float16)
        with torch.no_grad():
            logits = model(x).logits[0].float()
        lp = torch.log_softmax(logits, dim=-1).cpu().numpy()
        np.save(logit_dir / f"{u['utt_id']}.npy", lp.astype(args.dtype))
        hyp = proc.decode(lp.argmax(-1))   # collapses repeats, drops blank, "|" -> space
        rows.append({**{k: u[k] for k in FIELDS}, "frames": lp.shape[0], "hyp_greedy_raw": hyp})
        if i % 25 == 0 or i == len(utts):
            print(f"  {i}/{len(utts)}  {time.time() - t0:.0f}s", flush=True)

    with open(args.out / "utterances.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    info = {
        "model": MMS_REPO, "revision": MMS_REVISION, "adapter": args.lang, "manifest": str(args.manifest),
        "n_utts": len(rows), "total_audio_s": round(sum(r["dur"] for r in rows), 2),
        "logits": f"logits/{{utt_id}}.npy, {args.dtype} (frames, {len(labels)}) natural-log softmax, 50 frames/s",
        "vocab_size": len(labels), "blank_id": blank, "labels": "labels.json",
        "greedy": "argmax per frame, collapse repeats, drop blank, '|' -> space (Wav2Vec2CTCTokenizer.decode)",
        "preprocessing": "Wav2Vec2FeatureExtractor (zero-mean unit-var waveform), batch size 1, fp16 weights",
        "torch": torch.__version__, "python": platform.python_version(),
        "runtime_s": round(time.time() - t0, 1),
    }
    (args.out / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
