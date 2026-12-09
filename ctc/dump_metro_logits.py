"""
CTC arm, step 1: run Metro-ASR Small once on the utterances of a manifest
(made by dataset/make_manifest.py), save frame-level log-probabilities and a
greedy transcript. Everything downstream (E0 greedy, E1-E3 hotword decoding)
reads the saved log-probs, so the GPU is only needed here.

Preprocessing is Metro's own (metro_asr.data.features.LogMelFeatureExtractor,
built from the checkpoint's config.yaml): torchaudio MelSpectrogram
(n_fft 512, win 400, hop 160, 80 Slaney mels, power 2, center/reflect pad),
natural log with floor 1e-10, then per-utterance mean/std normalisation.
Each utterance is run on its own (batch size 1), exactly as
MetroASREngine.transcribe does, so no padding enters the features.

  python ctc/dump_metro_logits.py --corpus ../ArzEn_SpeechCorpus_1.0 \
      --manifest manifests/dev200_seed42.tsv --model-dir ../models/metro-small \
      --out ../outputs/metro_dev200

Writes to --out:
  logits/{utt_id}.npy   (frames, 5000) natural-log softmax, 25 frames/s
  utterances.tsv        manifest columns + frames + hyp_greedy_raw
  run_info.json         model revision, preprocessing, dtype, runtime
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

METRO_REPO = "mohammedaly22/Metro-ASR-Small"
METRO_REVISION = "7eec4c6006b36ee014901f67d7caab7e16bad6dd"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"],
                    help="storage dtype of saved log-probs (float16 halves disk use; "
                         "greedy output from float16 matched live output 200/200 on dev200)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from metro_asr.engine import MetroASREngine  # imported late: slow, noisy import

    utts = read_manifest(args.manifest, args.corpus)
    print(f"{args.manifest}: {len(utts)} utterances")
    engine = MetroASREngine.from_local(
        config_path=str(args.model_dir / "config.yaml"),
        checkpoint_path=str(args.model_dir / "model.pt"),
        tokenizer_dir=str(args.model_dir),
        device=args.device,
    )
    model, fx, tok = engine.model, engine.feature_extractor, engine.tokenizer

    logit_dir = args.out / "logits"
    logit_dir.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    for i, (u, clip) in enumerate(cut_clips(utts), 1):
        feats = fx(torch.from_numpy(clip.copy())).unsqueeze(0).to(args.device)
        flen = torch.tensor([feats.shape[1]], dtype=torch.long, device=args.device)
        with torch.no_grad():
            log_probs, out_len, _ = model(feats, flen)
        T = int(out_len[0])
        lp = log_probs[0, :T].float().cpu().numpy()
        np.save(logit_dir / f"{u['utt_id']}.npy", lp.astype(args.dtype))
        hyp = tok.decode(model.decode_greedy(log_probs, out_len)[0])
        rows.append({**{k: u[k] for k in FIELDS}, "frames": T, "hyp_greedy_raw": hyp})
        if i % 25 == 0 or i == len(utts):
            print(f"  {i}/{len(utts)}  {time.time() - t0:.0f}s")

    with open(args.out / "utterances.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    info = {
        "model": METRO_REPO, "revision": METRO_REVISION, "manifest": str(args.manifest),
        "n_utts": len(rows), "total_audio_s": round(sum(r["dur"] for r in rows), 2),
        "logits": f"logits/{{utt_id}}.npy, {args.dtype} (frames, vocab) natural-log softmax, 25 frames/s",
        "vocab_size": tok.vocab_size, "blank_id": tok.blank_id,
        "id_mapping": "model id = SentencePiece id + 3; 0 blank, 1 unk, 2 pad",
        "greedy": "argmax per frame, collapse repeats, drop blank (MetroASR.decode_greedy)",
        "preprocessing": "Metro LogMelFeatureExtractor: n_fft 512, win 400, hop 160, 80 slaney mels, "
                         "log(clamp 1e-10), per-utterance mean/std normalisation; batch size 1",
        "device": args.device, "torch": torch.__version__, "python": platform.python_version(),
        "runtime_s": round(time.time() - t0, 1),
    }
    (args.out / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
