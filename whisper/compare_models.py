"""
Whisper arm: compare pretrained Whisper checkpoints on the shared dev_terms_v1 set
(492 dev utterances), with NO contextual biasing (this is E0 for every model).

Decoding is the same as whisper/Whisper_Contextual_Biasing_Experiments.ipynb, E0:
  language="ar", task="transcribe", greedy (1 beam, no sampling, no temperature
  fallback), no timestamps, batch size 1, fp16 on CUDA, and the same
  train-calibrated output cap (99.9th percentile of train tokens/s x 1.5,
  x duration + 20, at most 440 tokens).

Cap / loop detection: transformers 4.51 strips <|endoftext|> from Whisper's
returned sequence, so its presence cannot be tested. An output hit the cap
when its text tokens fill the whole max_new_tokens budget. Loop flags (as in
the notebooks): cap hit, gzip compression ratio > 2.4, or a 1-6 word chunk
repeated 5+ times in a row.

Scoring: evaluation/metrics.py (shared normalisation arzen_v1.2, rare-term
lexicon, 95% percentile bootstrap over recordings, 1,000 draws, seed 0).
Selection rule: lowest WER on all 492 utterances; paired CIs vs the best.

  python whisper/compare_models.py --corpus ../ArzEn_SpeechCorpus_1.0 \
      --out ../outputs/whisper_model_cmp_v2
  (add --models small --limit 6 for a quick smoke test)

Resumable: every decode is appended to <out>/<model>/decodes.jsonl at once.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "evaluation"), str(ROOT / "dataset")]
from make_manifest import cut_clips, load_utterances, read_manifest  # noqa: E402
from metrics import (COUNT_FIELDS, _unit_matrix, _units, bootstrap,  # noqa: E402
                     load_terms, read_tsv, score_rows)
from normalize import POLICY_VERSION  # noqa: E402

MODELS = {   # tag -> (hub id, revision); large-v3 and turbo = the SHAs pinned in Mirolla's notebooks
    "small": ("openai/whisper-small", None),
    "medium": ("openai/whisper-medium", None),
    "large-v2": ("openai/whisper-large-v2", None),
    "large-v3": ("openai/whisper-large-v3", "06f233fe06e710322aca913c1bc4249a0d71fce1"),
    "large-v3-turbo": ("openai/whisper-large-v3-turbo", "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"),
}
CAP_RULE = dict(percentile=99.9, margin=1.5, offset=20, abs_cap=440, min_dur_s=1.0)
LOOP = dict(gzip_ratio=2.4, repeat_min=5, repeat_max_ngram=6)
SR = 16000


def gzip_ratio(text: str) -> float:
    b = text.encode("utf-8")
    return len(b) / len(gzip.compress(b)) if b else 0.0


def max_repeat(words: list[str], max_n: int) -> int:
    best = 1 if words else 0
    for n in range(1, max_n + 1):
        i = 0
        while i + n <= len(words):
            chunk, reps = words[i:i + n], 1
            while words[i + reps * n:i + (reps + 1) * n] == chunk:
                reps += 1
            best = max(best, reps)
            i += n * reps if reps > 1 else 1
    return best


def token_cap_rule(tok, corpus: Path) -> dict:
    """Output cap from TRAIN references only (same rule as the notebooks)."""
    import re
    tag = re.compile(r"\[[^\]]*\]|<[^>]*>|\([A-Z]+\)")
    train = load_utterances(corpus, "train")
    n = np.array([len(tok.encode(" " + re.sub(r"\s+", " ", tag.sub(" ", u["ref_raw"]).replace("+", "")
                                                    .replace("#", "").replace("*", " ")).strip(),
                                 add_special_tokens=False)) for u in train])
    d = np.array([u["dur"] for u in train])
    use = d >= CAP_RULE["min_dur_s"]
    pct = float(np.percentile(n[use] / d[use], CAP_RULE["percentile"]))
    return dict(CAP_RULE, tokens_per_s=math.ceil(CAP_RULE["margin"] * pct * 10) / 10, train_rate_pctl=pct)


def cap_tokens(cap: dict, dur: float) -> int:
    return int(min(cap["abs_cap"], math.ceil(cap["tokens_per_s"] * dur) + cap["offset"]))


def decode_model(tag: str, rows: list[dict], args, out_dir: Path) -> dict:
    import huggingface_hub
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    mid, rev = MODELS[tag]
    rev = rev or huggingface_hub.HfApi().model_info(mid).sha
    out_dir.mkdir(parents=True, exist_ok=True)
    store_path = out_dir / "decodes.jsonl"
    done = {}
    if store_path.exists():
        for line in store_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("revision") == rev and r.get("language") == args.language:
                done[r["utt_id"]] = r
    todo = [r for r in rows if r["utt_id"] not in done]
    print(f"[{tag}] {mid}@{rev[:10]} | cached {len(rows) - len(todo)} | to decode {len(todo)}", flush=True)

    proc = WhisperProcessor.from_pretrained(mid, revision=rev)
    cap_file = out_dir / "token_cap.json"
    cap = json.loads(cap_file.read_text()) if cap_file.exists() else token_cap_rule(proc.tokenizer, args.corpus)
    cap_file.write_text(json.dumps(cap, indent=1))
    info = dict(model=tag, id=mid, revision=rev, language=args.language, cap=cap)
    if not todo:
        return dict(info, recs=done)

    model = WhisperForConditionalGeneration.from_pretrained(
        mid, revision=rev, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map="cuda").eval()  # straight to GPU: low RAM
    eot = proc.tokenizer.convert_tokens_to_ids("<|endoftext|>")
    gen_kw = dict(task="transcribe", num_beams=1, do_sample=False, return_timestamps=False)
    if args.language != "none":
        gen_kw["language"] = args.language
    t_start = time.perf_counter()
    todo_ids = {r["utt_id"] for r in todo}
    with open(store_path, "a", encoding="utf-8") as f:
        n = 0
        for u, clip in cut_clips(rows):
            if u["utt_id"] not in todo_ids:
                continue
            new = cap_tokens(cap, u["dur"])
            t0 = time.perf_counter()
            feats = proc.feature_extractor(clip, sampling_rate=SR, return_tensors="pt").input_features
            with torch.inference_mode():
                seq = model.generate(input_features=feats.to("cuda", torch.float16), max_new_tokens=new, **gen_kw)
            torch.cuda.synchronize()
            ids = seq[0].tolist()
            text_ids = [t for t in ids if t < eot]
            hyp = proc.tokenizer.decode(text_ids, skip_special_tokens=True).strip()
            rep, gz = max_repeat(hyp.split(), LOOP["repeat_max_ngram"]), gzip_ratio(hyp)
            hit_cap = len(text_ids) >= new
            rec = dict(utt_id=u["utt_id"], model=tag, revision=rev, language=args.language, hyp_raw=hyp,
                       n_tokens=len(text_ids), max_new_tokens=new, hit_cap=hit_cap,
                       gzip_ratio=round(gz, 3), max_repeat=rep,
                       loop=hit_cap or gz > LOOP["gzip_ratio"] or rep >= LOOP["repeat_min"],
                       latency_s=round(time.perf_counter() - t0, 4))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done[u["utt_id"]] = rec
            n += 1
            if n % 50 == 0 or n == len(todo):
                el = time.perf_counter() - t_start
                print(f"  {n}/{len(todo)} | {el / 60:.1f} min | {el / n:.2f} s/utt", flush=True)
    del model
    torch.cuda.empty_cache()
    return dict(info, recs=done)


def score(refs, hyps, terms, cluster="rec_id", n_boot=1000, seed=0):
    rows = score_rows(refs, hyps, terms, {})
    U = _unit_matrix(rows, _units(refs, cluster))
    return rows, U, bootstrap(U, n_boot, seed)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, type=Path)
    ap.add_argument("--manifest", type=Path, default=ROOT / "manifests" / "dev_terms_v1.tsv")
    ap.add_argument("--terms", type=Path, default=ROOT / "lexicon" / "terms_rare_v1.txt")
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--language", default="ar", help='forced language token, or "none" for auto-detect')
    ap.add_argument("--limit", type=int, default=0, help="first N utterances only (smoke test; not scored)")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    refs = read_tsv(args.manifest)
    rows = read_manifest(args.manifest, args.corpus)
    if args.limit:
        rows, refs = rows[:args.limit], refs[:args.limit]
    terms = load_terms(args.terms)
    runs = {}
    for tag in args.models:
        runs[tag] = decode_model(tag, rows, args, args.out / tag)
        recs = runs[tag]["recs"]
        with open(args.out / tag / "hyps.tsv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t", lineterminator="\n")
            w.writerow(["utt_id", "hyp_raw"])
            w.writerows([r["utt_id"], recs[r["utt_id"]]["hyp_raw"]] for r in refs)
    if args.limit:
        for tag, run in runs.items():
            for r in refs:
                x = run["recs"][r["utt_id"]]
                print(f"{tag} {r['utt_id']} cap={x['hit_cap']} rep={x['max_repeat']} | {x['hyp_raw'][:90]}")
        return

    # ---- scoring: all 492, plus the subset where NO model looped ----
    clean = [r for r in refs if not any(run["recs"][r["utt_id"]]["loop"] for run in runs.values())]
    table, U = [], {}
    for tag, run in runs.items():
        hyps = {u: x["hyp_raw"] for u, x in run["recs"].items()}
        _, U[tag], res = score(refs, hyps, terms)
        _, _, res_clean = score(clean, hyps, terms)
        recs = [run["recs"][r["utt_id"]] for r in refs]
        (args.out / tag / "scores_all.json").write_text(json.dumps(dict(
            meta=dict(normalisation=POLICY_VERSION, manifest=args.manifest.name, n_utts=len(refs), unit="rec_id",
                      n_boot=1000, seed=0, **{k: run[k] for k in ("id", "revision", "language")}),
            metrics=res, metrics_loopfree_common=res_clean), indent=1))
        pct = lambda m, d=res: 100 * d[m]["value"]
        table.append(dict(model=tag, checkpoint=f"{run['id']}@{run['revision']}",
                          WER=round(pct("wer"), 2),
                          WER_CI="[%.2f, %.2f]" % tuple(100 * v for v in res["wer"]["ci95"]),
                          CER=round(pct("cer"), 2), nonterm_WER=round(pct("nonterm_wer"), 2),
                          term_recall=round(pct("term_recall"), 2), term_precision=round(pct("term_precision"), 2),
                          eng_recall=round(pct("eng_recall"), 2),
                          WER_loopfree_common=round(pct("wer", res_clean), 2),
                          loop_rate=round(100 * np.mean([x["loop"] for x in recs]), 2),
                          hit_cap_rate=round(100 * np.mean([x["hit_cap"] for x in recs]), 2),
                          latency_mean_s=round(float(np.mean([x["latency_s"] for x in recs])), 3)))
    table.sort(key=lambda r: r["WER"])
    best = table[0]["model"]
    for row in table:
        if row["model"] != best:
            d = bootstrap(U[best], 1000, 0, U[row["model"]])["wer"]
            row["dWER_vs_best"] = "%+.2f [%+.2f, %+.2f]" % (100 * d["value"], 100 * d["ci95"][0], 100 * d["ci95"][1])
        else:
            row["dWER_vs_best"] = ""
    with open(args.out / "model_comparison.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    (args.out / "selection.json").write_text(json.dumps(dict(
        rule="lowest WER on all utterances of the manifest", best=best, n_utts=len(refs),
        n_loopfree_common=len(clean), language=args.language, normalisation=POLICY_VERSION), indent=1))
    print(f"\n{len(refs)} utterances | loop-free in every model: {len(clean)}")
    for row in table:
        print(f"{row['model']:15s} WER {row['WER']:6.2f} {row['WER_CI']:17s} loop-free {row['WER_loopfree_common']:6.2f}"
              f" | term recall {row['term_recall']:6.2f} | loops {row['loop_rate']:5.2f}% | {row['dWER_vs_best']}")


if __name__ == "__main__":
    main()
