"""
CTC arm, candidate replacement model: run the encoder and CTC head of
AI71ai/Sirocco-ASR-v1 once on the utterances of a manifest and save frame-level
log-probabilities plus a greedy transcript, in the same layout as
dump_mms_logits.py. The model's attention decoder is NOT used: hotword biasing
needs the CTC head alone.

Settings: the head's default output style (digits off, latin off), one utterance
at a time, the model's own feature extractor. Loads code from the model
repository (trust_remote_code), pinned to a revision whose code was read.

The greedy transcript uses the full vocabulary (16,384 pieces + blank). Saved
log-probs are normalised over the full vocabulary, but only blank and pieces
made of Arabic, a-z/A-Z, digits and basic punctuation are stored. The number of
frames whose best token is not stored is reported.

  python ctc/dump_sirocco_logits.py --corpus ../ArzEn_SpeechCorpus_1.0 \
      --manifest manifests/dev_terms_v1.tsv --out ../outputs/sirocco_dev_terms

Writes to --out:
  logits/{utt_id}.npy   (frames, len(labels)) natural-log softmax, float16, 12.5 frames/s
  labels.json           CTC labels by column (column 0 = blank -> "")
  utterances.tsv        manifest columns + frames + hyp_greedy_raw
  run_info.json         model revision, runtime, stored-column check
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

REPO = "AI71ai/Sirocco-ASR-v1"
REVISION = "c3abe7b714b0ae525bee8271d4f779ea961924e6"
KEEP = re.compile(r"[▁A-Za-z0-9.,?!'%:\-\u0600-\u06ff]+")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--limit", type=int, help="only the first N utterances (smoke test)")
    args = ap.parse_args()

    import transformers
    from transformers import AutoModelForSpeechSeq2Seq

    utts = read_manifest(args.manifest, args.corpus)[: args.limit]
    print(f"{args.manifest}: {len(utts)} utterances", flush=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        REPO, revision=REVISION, trust_remote_code=True, device_map="cuda").eval()
    proc = model._processor()
    tok, head = proc.tokenizer, model.ctc_head
    pieces = tok.convert_ids_to_tokens(list(range(head.blank)))
    cols = [head.blank] + [i for i, p in enumerate(pieces) if KEEP.fullmatch(p or "")]
    labels = [""] + [pieces[i] for i in cols[1:]]
    keep = torch.zeros(head.blank + 1, dtype=torch.bool)
    keep[cols] = True
    cols_t = torch.tensor(cols, device="cuda")
    dtype = next(model.model.parameters()).dtype

    logit_dir = args.out / "logits"
    logit_dir.mkdir(parents=True, exist_ok=True)
    (args.out / "labels.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
    rows, outside, frames, t0 = [], 0, 0, time.time()
    for i, (u, clip) in enumerate(cut_clips(utts), 1):
        f = proc.feature_extractor([clip], sampling_rate=16000, return_tensors="pt")
        with torch.inference_mode():
            enc = model.model.encoder(f["input_features"].to("cuda", dtype),
                                      attention_mask=f["attention_mask"].to("cuda"))
            logits = head(enc.last_hidden_state.to(head.out.weight.dtype), enc.attention_mask, False, False)[0]
            lp = logits[: int(enc.attention_mask[0].sum())].float().log_softmax(-1)
            ids = lp.argmax(-1).cpu()
            stored = lp[:, cols_t].cpu().numpy().astype(np.float16)
        outside += int((~keep[ids]).sum())
        frames += len(ids)
        np.save(logit_dir / f"{u['utt_id']}.npy", stored)
        seq = [x for x in torch.unique_consecutive(ids).tolist() if x != head.blank]
        hyp = tok.decode(seq, skip_special_tokens=True).strip()
        rows.append({**{k: u[k] for k in FIELDS}, "frames": len(ids), "hyp_greedy_raw": hyp})
        if i % 100 == 0 or i == len(utts):
            print(f"  {i}/{len(utts)}  {time.time() - t0:.0f}s", flush=True)

    with open(args.out / "utterances.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    info = {
        "model": REPO, "revision": REVISION, "part": "encoder + CTC head only, digits=False, latin=False",
        "manifest": str(args.manifest), "n_utts": len(rows),
        "total_audio_s": round(sum(r["dur"] for r in rows), 2),
        "vocab_size": head.blank + 1, "stored_columns": len(cols), "blank_column": 0,
        "frames": frames, "frames_best_token_not_stored": outside,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "python": platform.python_version(), "runtime_s": round(time.time() - t0, 1),
    }
    (args.out / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
