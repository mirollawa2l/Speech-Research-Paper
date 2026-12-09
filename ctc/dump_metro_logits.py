"""
Step 1 (CTC arm): run Metro-ASR Small once on a fixed-seed sample of ArzEn
utterances, save frame-level log-probabilities and a greedy transcript.

Everything downstream (E0 greedy, E1-E3 hotword decoding) reads the saved
log-probs, so the GPU is only needed here.

Preprocessing is Metro's own (metro_asr.data.features.LogMelFeatureExtractor,
built from the checkpoint's config.yaml): torchaudio MelSpectrogram
(n_fft 512, win 400, hop 160, 80 Slaney mels, power 2, center/reflect pad),
natural log with floor 1e-10, then per-utterance mean/std normalisation.
Each utterance is run on its own (batch size 1), exactly as
MetroASREngine.transcribe does, so no padding enters the features.

Clips are cut from the full interview recordings with the Kaldi `segments`
times; the raw recordings and transcripts are never modified.

Example:
  python ctc/dump_metro_logits.py \
      --corpus ../ArzEn_SpeechCorpus_1.0 --model-dir ../models/metro-small \
      --split dev --n 200 --seed 42 --out ../outputs/metro_dev200
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

METRO_REPO = "mohammedaly22/Metro-ASR-Small"
METRO_REVISION = "7eec4c6006b36ee014901f67d7caab7e16bad6dd"
SR = 16000


def load_utterances(corpus: Path, split: str) -> list[dict]:
    """Utterances of one split. Membership = exact recording-ID match."""
    rec_ids = set((corpus / "splits" / split).read_text(encoding="utf-8").split())
    text = {}
    with open(corpus / "ASR_files" / "text", encoding="utf-8") as f:
        for line in f:
            utt, _, ref = line.rstrip("\n").partition(" ")
            text[utt] = ref
    wav = {}
    with open(corpus / "ASR_files" / "wav.scp", encoding="utf-8") as f:
        for line in f:
            rec, path = line.split(None, 1)
            wav[rec] = corpus / "recordings" / Path(path.strip()).name
    utts = []
    with open(corpus / "ASR_files" / "segments", encoding="utf-8") as f:
        for line in f:
            utt, rec, beg, end = line.split()
            if rec in rec_ids:
                utts.append({
                    "utt_id": utt, "rec_id": rec, "wav": wav[rec],
                    "start": float(beg), "end": float(end),
                    "dur": round(float(end) - float(beg), 3), "ref_raw": text[utt],
                })
    return utts


def select(utts: list[dict], n: int, seed: int, min_dur: float, max_dur: float) -> list[dict]:
    pool = sorted((u for u in utts if min_dur <= u["dur"] <= max_dur), key=lambda u: u["utt_id"])
    if n <= 0 or n >= len(pool):
        return pool
    picked = random.Random(seed).sample(pool, n)
    return sorted(picked, key=lambda u: u["utt_id"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, type=Path)
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    ap.add_argument("--n", type=int, default=200, help="sample size; 0 = whole split")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-dur", type=float, default=0.5)
    ap.add_argument("--max-dur", type=float, default=30.0)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--clips-dir", type=Path, default=None,
                    help="optional: also write the cut 16 kHz clips as {utt_id}.wav")
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"],
                    help="storage dtype of saved log-probs (float16 halves disk use)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--allow-test", action="store_true",
                    help="required to touch the locked test split")
    args = ap.parse_args()

    if args.split == "test" and not args.allow_test:
        sys.exit("Test split is locked until the final run. Pass --allow-test only for that run.")

    from metro_asr.engine import MetroASREngine  # imported late: slow, noisy import

    utts = load_utterances(args.corpus, args.split)
    sample = select(utts, args.n, args.seed, args.min_dur, args.max_dur)
    print(f"{args.split}: {len(utts)} utterances, {len(sample)} selected "
          f"(seed {args.seed}, {args.min_dur}-{args.max_dur} s)")

    engine = MetroASREngine.from_local(
        config_path=str(args.model_dir / "config.yaml"),
        checkpoint_path=str(args.model_dir / "model.pt"),
        tokenizer_dir=str(args.model_dir),
        device=args.device,
    )
    model, fx, tok = engine.model, engine.feature_extractor, engine.tokenizer

    logit_dir = args.out / "logits"
    logit_dir.mkdir(parents=True, exist_ok=True)
    if args.clips_dir:
        args.clips_dir.mkdir(parents=True, exist_ok=True)

    recordings: dict[Path, np.ndarray] = {}
    rows = []
    t0 = time.time()
    for i, u in enumerate(sample, 1):
        if u["wav"] not in recordings:
            audio, sr = sf.read(u["wav"], dtype="float32", always_2d=True)
            if sr != SR:
                sys.exit(f"{u['wav']}: expected {SR} Hz, got {sr}")
            recordings[u["wav"]] = audio.mean(axis=1)
        clip = recordings[u["wav"]][round(u["start"] * SR): round(u["end"] * SR)]
        if args.clips_dir:
            sf.write(args.clips_dir / f"{u['utt_id']}.wav", clip, SR, subtype="PCM_16")

        feats = fx(torch.from_numpy(clip.copy())).unsqueeze(0).to(args.device)
        flen = torch.tensor([feats.shape[1]], dtype=torch.long, device=args.device)
        with torch.no_grad():
            log_probs, out_len, _ = model(feats, flen)
        T = int(out_len[0])
        lp = log_probs[0, :T].float().cpu().numpy()          # (T, 5000), natural log
        np.save(logit_dir / f"{u['utt_id']}.npy", lp.astype(args.dtype))

        ids = model.decode_greedy(log_probs, out_len)[0]
        hyp = tok.decode(ids)
        rows.append({**{k: u[k] for k in ("utt_id", "rec_id", "start", "end", "dur")},
                     "frames": T, "ref_raw": u["ref_raw"], "hyp_greedy_raw": hyp})
        if i % 25 == 0 or i == len(sample):
            print(f"  {i}/{len(sample)}  {time.time() - t0:.0f}s")

    with open(args.out / "utterances.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", quoting=csv.QUOTE_MINIMAL)
        w.writeheader()
        w.writerows(rows)

    info = {
        "model": METRO_REPO, "revision": METRO_REVISION,
        "split": args.split, "n_in_split": len(utts), "n_selected": len(sample),
        "seed": args.seed, "duration_filter_s": [args.min_dur, args.max_dur],
        "total_audio_s": round(sum(r["dur"] for r in rows), 2),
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
