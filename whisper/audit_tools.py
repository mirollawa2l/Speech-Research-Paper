"""
Audit helpers for the Whisper arm. Scoring only: no model, no GPU.

Everything here works on saved outputs (decodes.jsonl, hyps/<cond>.tsv, lists/<cond>.json)
and on the shared evaluation code, which it imports unchanged:

* loop flags recomputed from stored token counts (fixes the 100% "hit_cap" artefact of the
  model-comparison notebook, where transformers 4.51 strips <|endoftext|> from the output);
* an independent WER/CER/term counter (plain dynamic programming, no rapidfuzz) that must agree
  with metrics.utterance_counts on every utterance;
* paired tests: exact sign-flip permutation over recordings (13 recordings -> 8,192 relabelings)
  and a Holm correction for a family of comparisons;
* diagnostics the summary tables do not show: term recall split by "term was in the prompt" vs
  "term was not in the prompt", and false insertions split into listed vs unlisted terms.

Used by whisper/rescore_audit.py and by the notebooks' audit cells.
"""
from __future__ import annotations

import itertools
import math
import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from metrics import COUNT_FIELDS, find_terms, utterance_counts  # noqa: E402
from normalize import ARZEN_V1, normalize  # noqa: E402

LOOP = dict(gzip_ratio_threshold=2.4, repeat_min_consecutive=5, repeat_max_ngram=6)   # as in both notebooks


# ------------------------------------------------------------------ loop flags
def gzip_ratio(text: str) -> float:
    b = text.encode("utf-8")
    return len(b) / len(zlib.compress(b)) if b else 0.0


def max_consecutive_repeat(words: list[str], max_n: int) -> int:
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


def hit_cap(rec: dict) -> bool:
    """An output hit the length cap only if it used every allowed new token.

    transformers 4.51 removes <|endoftext|> from Whisper's returned sequence, so "no EOT in the
    output" is true for every decode and cannot be used as the cap test."""
    return rec["n_tokens"] + rec.get("n_special_in_text", 0) >= rec["max_new_tokens"]


def loop_flags(text: str, capped: bool) -> dict:
    ratio = gzip_ratio(text)
    rep = max_consecutive_repeat(text.split(), LOOP["repeat_max_ngram"])
    f = dict(hit_cap=bool(capped), gzip_ratio=round(ratio, 3), gzip_flag=ratio > LOOP["gzip_ratio_threshold"],
             max_repeat=rep, repeat_flag=rep >= LOOP["repeat_min_consecutive"])
    f["loop"] = f["hit_cap"] or f["gzip_flag"] or f["repeat_flag"]
    return f


def refresh_flags(rec: dict) -> dict:
    """Return a copy of a cached decode record with loop flags recomputed from its token counts.
    The raw output (hyp_raw, tokens) is not touched."""
    out = dict(rec)
    out.update(loop_flags(rec["hyp_raw"], hit_cap(rec)))
    out["hit_cap_as_logged"] = rec.get("hit_cap")
    return out


# ------------------------------------------------- independent utterance counts
def edit_ops(r: list, h: list) -> tuple[int, int, int]:
    """(substitutions, deletions, insertions) of a minimum-cost alignment; plain DP."""
    n, m = len(r), len(h)
    prev = list(range(m + 1))
    back = [[0] * (m + 1) for _ in range(n + 1)]       # 0 diag, 1 up (deletion), 2 left (insertion)
    for j in range(1, m + 1):
        back[0][j] = 2
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        back[i][0] = 1
        for j in range(1, m + 1):
            d = prev[j - 1] + (r[i - 1] != h[j - 1])
            u, le = prev[j] + 1, cur[j - 1] + 1
            cur[j], back[i][j] = min((d, 0), (u, 1), (le, 2))
        prev = cur
    i, j, s, dl, ins = n, m, 0, 0, 0
    while i or j:
        b = back[i][j]
        if b == 0:
            s += r[i - 1] != h[j - 1]; i -= 1; j -= 1
        elif b == 1:
            dl += 1; i -= 1
        else:
            ins += 1; j -= 1
    assert s + dl + ins == prev[m]
    return s, dl, ins


def _term_bag(tokens: list[str], terms) -> Counter:
    """Longest-first, left-to-right, non-overlapping whole-token matches (own implementation)."""
    terms = sorted(terms, key=lambda t: (-len(t), t))
    out, i = Counter(), 0
    while i < len(tokens):
        for t in terms:
            if tuple(tokens[i:i + len(t)]) == t:
                out[t] += 1; i += len(t); break
        else:
            i += 1
    return out


def _strip(tokens, terms):
    terms = sorted(terms, key=lambda t: (-len(t), t))
    out, i = [], 0
    while i < len(tokens):
        for t in terms:
            if tuple(tokens[i:i + len(t)]) == t:
                i += len(t); break
        else:
            out.append(tokens[i]); i += 1
    return out


def independent_counts(ref_raw: str, hyp_raw: str, terms, ctx=None) -> dict:
    ref, hyp = normalize(ref_raw, ARZEN_V1), normalize(hyp_raw, ARZEN_V1)
    r, h = ref.split(), hyp.split()
    s, d, i = edit_ops(r, h)
    cs, cd, ci = edit_ops(list(ref), list(hyp))
    rt, ht = _term_bag(r, terms), _term_bag(h, terms)
    ctx = ctx or []
    rl, hl = _term_bag(r, ctx), _term_bag(h, ctx)
    mask = sorted(set(terms) | set(ctx))
    rn, hn = _strip(r, mask), _strip(h, mask)
    return dict(ref_words=len(r), word_errors=s + d + i, subs=s, dels=d, ins=i,
                ref_chars=len(ref), char_errors=cs + cd + ci,
                term_ref=sum(rt.values()), term_hyp=sum(ht.values()), term_tp=sum((rt & ht).values()),
                term_fi=sum((ht - rt).values()),
                list_ref=sum(rl.values()), list_hyp=sum(hl.values()), list_fi=sum((hl - rl).values()),
                nonterm_ref_words=len(rn), nonterm_errors=sum(edit_ops(rn, hn)))


CHECK_FIELDS = ["ref_words", "word_errors", "ref_chars", "char_errors", "term_ref", "term_hyp", "term_tp",
                "term_fi", "list_ref", "list_hyp", "list_fi", "nonterm_ref_words", "nonterm_errors"]


def crosscheck(refs: list[dict], hyps: dict[str, str], terms, lists: dict | None = None) -> list[dict]:
    """Score every utterance twice (shared metrics.py and the independent counter) and raise on
    any disagreement. Returns the independent rows (with S/D/I), keyed like metrics.score_rows."""
    lists = lists or {}
    rows, bad = [], []
    for r in refs:
        u = r["utt_id"]
        if u not in hyps:
            raise ValueError(f"{u}: no hypothesis (missing outputs are never dropped silently)")
        a = utterance_counts(r["ref_raw"], hyps[u], terms, lists.get(u))
        b = independent_counts(r["ref_raw"], hyps[u], terms, lists.get(u))
        diff = [f for f in CHECK_FIELDS if a[f] != b[f]]
        if diff:
            bad.append((u, diff))
        rows.append({"utt_id": u, "rec_id": r.get("rec_id", ""), **b})
    if bad:
        raise AssertionError(f"{len(bad)} utterances disagree between metrics.py and the independent counter, "
                             f"e.g. {bad[:3]}")
    return rows


# --------------------------------------------------------------- statistics
_IDX = {f: k for k, f in enumerate(COUNT_FIELDS)}
_METRIC = {   # metric -> (numerator field, denominator field, scale)
    "wer": ("word_errors", "ref_words", 1), "cer": ("char_errors", "ref_chars", 1),
    "term_recall": ("term_tp", "term_ref", 1), "term_precision": ("term_tp", "term_hyp", 1),
    "term_fi_per_1k": ("term_fi", "ref_words", 1000), "list_fi_per_1k": ("list_fi", "ref_words", 1000),
    "nonterm_wer": ("nonterm_errors", "nonterm_ref_words", 1),
}


def _vmetric(S: np.ndarray, metric: str) -> np.ndarray:
    num, den, sc = _METRIC[metric]
    with np.errstate(divide="ignore", invalid="ignore"):
        return sc * S[..., _IDX[num]] / S[..., _IDX[den]]


def signflip_test(U_a: np.ndarray, U_b: np.ndarray, metric: str, n_mc: int = 20000, seed: int = 0) -> dict:
    """Paired permutation test of metric(B) - metric(A) with whole units (recordings) as the
    exchangeable blocks: under H0 the A/B labels of a recording can be swapped. Exact for up to
    16 units, Monte Carlo otherwise. Two-sided p with the observed relabeling counted."""
    n = len(U_a)
    if n <= 16:
        masks = np.array(list(itertools.product((0, 1), repeat=n)), dtype=np.float64)
    else:
        masks = np.random.default_rng(seed).integers(0, 2, (n_mc, n)).astype(np.float64)
        masks[0] = 0
    A = masks @ U_b + (1 - masks) @ U_a
    B = masks @ U_a + (1 - masks) @ U_b
    stat = _vmetric(B, metric) - _vmetric(A, metric)
    obs = float(_vmetric(U_b.sum(0), metric) - _vmetric(U_a.sum(0), metric))
    stat = stat[~np.isnan(stat)]
    p = float(np.mean(np.abs(stat) >= abs(obs) - 1e-12)) if len(stat) else float("nan")
    return {"diff": obs, "p": p, "n_units": n, "exact": n <= 16, "n_relabelings": int(len(masks))}


def holm(pvals: dict) -> dict:
    """Holm-Bonferroni adjusted p-values (family-wise error control)."""
    keys = sorted((k for k in pvals if pvals[k] == pvals[k]), key=lambda k: pvals[k])
    m, out, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        out[k] = run
    return out


# ------------------------------------------------------------- diagnostics
def recall_by_listing(refs: list[dict], hyps: dict[str, str], terms, lists: dict) -> dict:
    """Term recall split by whether the spoken term was in that utterance's prompt list.
    Answers: does a list help the terms it contains, or does any prompt shift the output?"""
    acc = {"in_list": [0, 0], "not_in_list": [0, 0]}
    for r in refs:
        u = r["utt_id"]
        rt = _term_bag(normalize(r["ref_raw"]).split(), terms)
        ht = _term_bag(normalize(hyps[u]).split(), terms)
        listed = set(lists.get(u, []))
        for t, n in rt.items():
            k = "in_list" if t in listed else "not_in_list"
            acc[k][0] += min(n, ht.get(t, 0)); acc[k][1] += n
    return {k: {"tp": tp, "ref": ref, "recall": tp / ref if ref else float("nan")} for k, (tp, ref) in acc.items()}


def fi_breakdown(refs: list[dict], hyps: dict[str, str], terms, lists: dict) -> dict:
    """False insertions of lexicon terms, split into terms that were in the prompt (likely prompt
    copying) and terms that were not."""
    out = {"listed": 0, "unlisted": 0, "utts_with_fi": 0}
    for r in refs:
        u = r["utt_id"]
        rt = _term_bag(normalize(r["ref_raw"]).split(), terms)
        ht = _term_bag(normalize(hyps[u]).split(), terms)
        listed = set(lists.get(u, []))
        extra = ht - rt
        out["utts_with_fi"] += bool(extra)
        for t, n in extra.items():
            out["listed" if t in listed else "unlisted"] += n
    return out


def arabic_script_share(text: str) -> float:
    """Share of letters in Arabic script: a cheap check that language='ar' really was forced
    when the decoder prefix is not returned and cannot be inspected."""
    letters = [c for c in text if c.isalpha()]
    return sum("؀" <= c <= "ۿ" for c in letters) / len(letters) if letters else float("nan")


def tokens_of_terms(text: str, terms) -> list[tuple]:
    return [h[2] for h in find_terms(normalize(text).split(), terms)]


def binomial_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson interval, for small counts such as 9/9 term precision in a 52-utterance pilot."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))
