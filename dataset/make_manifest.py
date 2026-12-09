"""
Build an utterance manifest for one ArzEn split, optionally a fixed-seed
sample, and optionally cut the 16 kHz utterance clips.

This is the ONE place utterances are selected. Both arms (CTC and Whisper)
must use it, so they are scored on identical utterances and references.

Split membership: the recording ID in Kaldi `segments` (e.g. C03-R01-S01) must
match a line of splits/<split> exactly -> 3,344 / 1,402 / 1,470 utterances.
Clips are cut from the full interview with the `segments` start/end times
(never use the full recording as an utterance). Raw files are never modified.

  python dataset/make_manifest.py --corpus ../ArzEn_SpeechCorpus_1.0 \
      --split dev --n 200 --seed 42 --out manifests/dev200_seed42.tsv \
      [--clips-dir ../processed/audio_16k]

Output TSV columns: utt_id, rec_id, start, end, dur, ref_raw  (ref_raw = untouched transcript)
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

SR = 16000
FIELDS = ["utt_id", "rec_id", "start", "end", "dur", "ref_raw"]


def load_utterances(corpus: Path, split: str) -> list[dict]:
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


def select(utts: list[dict], n: int, seed: int, min_dur: float = 0.5, max_dur: float = 30.0) -> list[dict]:
    """Duration filter, then random.Random(seed).sample from the utt_id-sorted pool; output sorted by utt_id."""
    pool = sorted((u for u in utts if min_dur <= u["dur"] <= max_dur), key=lambda u: u["utt_id"])
    if n <= 0 or n >= len(pool):
        return pool
    return sorted(random.Random(seed).sample(pool, n), key=lambda u: u["utt_id"])


def cut_clips(utts: list[dict]):
    """Yield (utt, float32 mono clip at 16 kHz). Each recording is read once."""
    import numpy as np
    import soundfile as sf
    cache: dict[Path, np.ndarray] = {}
    for u in utts:
        if u["wav"] not in cache:
            audio, sr = sf.read(u["wav"], dtype="float32", always_2d=True)
            if sr != SR:
                sys.exit(f"{u['wav']}: expected {SR} Hz, got {sr}")
            cache[u["wav"]] = audio.mean(axis=1)
        yield u, cache[u["wav"]][round(u["start"] * SR): round(u["end"] * SR)]


def write_manifest(utts: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(utts)


def read_manifest(path: Path, corpus: Path) -> list[dict]:
    """Read a manifest TSV back, with numeric fields and the recording path filled in."""
    wav = {}
    with open(corpus / "ASR_files" / "wav.scp", encoding="utf-8") as f:
        for line in f:
            rec, p = line.split(None, 1)
            wav[rec] = corpus / "recordings" / Path(p.strip()).name
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        r.update(start=float(r["start"]), end=float(r["end"]), dur=float(r["dur"]), wav=wav[r["rec_id"]])
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, type=Path)
    ap.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    ap.add_argument("--n", type=int, default=0, help="sample size; 0 = whole split (after duration filter)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-dur", type=float, default=0.5)
    ap.add_argument("--max-dur", type=float, default=30.0)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--clips-dir", type=Path, help="also write {utt_id}.wav clips (16 kHz PCM16)")
    ap.add_argument("--allow-test", action="store_true", help="required to touch the locked test split")
    args = ap.parse_args()
    if args.split == "test" and not args.allow_test:
        sys.exit("Test split is locked until the final run. Pass --allow-test only for that run.")

    utts = load_utterances(args.corpus, args.split)
    sample = select(utts, args.n, args.seed, args.min_dur, args.max_dur)
    write_manifest(sample, args.out)
    print(f"{args.split}: {len(utts)} utterances, {len(sample)} written to {args.out} "
          f"(seed {args.seed}, {args.min_dur}-{args.max_dur} s, {sum(u['dur'] for u in sample) / 60:.1f} min)")
    if args.clips_dir:
        import soundfile as sf
        args.clips_dir.mkdir(parents=True, exist_ok=True)
        for u, clip in cut_clips(sample):
            sf.write(args.clips_dir / f"{u['utt_id']}.wav", clip, SR, subtype="PCM_16")
        print(f"clips written to {args.clips_dir}")


if __name__ == "__main__":
    main()
