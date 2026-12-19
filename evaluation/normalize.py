"""
PROPOSED shared normalization for ArzEn Arabic-English ASR scoring.

Policy name: arzen_v1.3   (status: PROVISIONAL until the team confirms it)
v1.3 (2026-12-20): a space is put between touching Arabic and Latin letters (الhobbies -> ال hobbies;
    see NormConfig.script_split). References mark this with "+" and were already split, but some
    models (Sirocco, Whisper) write one word, so correctly heard English words counted as missed.
v1.1 (2026-12-09): "+" now splits by default (was join); see NormConfig.plus.
v1.2 (2026-12-10): "*" now splits by default (was strip). Asterisk audit on TRAIN:
    297 "*" tokens, all join the words of an English compound noun phrase
    (ال+bachelor*project, ال+dream*job, ال+R*and*D). Metro writes these with
    spaces (ال bachelor project), so stripping "*" made them unmatchable.

Principles
----------
* One function, applied identically to references and hypotheses.
* Raw transcripts / raw predictions are never modified; normalized copies are
  saved separately.
* Only orthographic noise is removed. No spelling correction, no
  transliteration, no number-to-words conversion, no splitting of clitics
  from Arabic words (only where the script changes, see v1.3).
* Anything not understood is NOT silently deleted:
    - unknown [TAGS] are kept (as "[tag]") so they show up in error analysis,
    - asterisk and '+' handling are explicit, configurable modes.

Pipeline order (order matters, see comments):
  1 NFKC + strip invisible/bidi chars       5 diacritics + tatweel
  2 Arabic-Indic digits -> ASCII            6 Arabic letter unification
  3 bracket tags (whitelist drop/keep)      7 lowercase (Latin only has case)
  4 '*' and '+' markers                     8 punctuation -> space (guarded)
                                            9 optional repeat collapse, whitespace
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, replace
from typing import Iterable

POLICY_VERSION = "arzen_v1.3-provisional"  # v1.1: "+" split; v1.2: "*" split; v1.3: script split


@dataclass(frozen=True)
class NormConfig:
    name: str = "arzen_v1"
    # Non-lexical event tags that are removed. Matching is case-insensitive.
    # Any OTHER bracketed tag is kept as a token "[tag]" (never silently dropped).
    drop_tags: frozenset = frozenset({"HES", "LAUGHTER", "HUM"})
    # "split" (default since v1.2): bachelor*project -> bachelor project
    # "strip": -> bachelorproject | "keep": leave the '*'
    asterisk: str = "split"
    # "split" (default since v1.1): ال+meeting -> ال meeting, matching how Metro writes it
    # and keeping the English term a separate word | "join": -> المeeting | "keep"
    plus: str = "split"
    script_split: bool = True    # الhobbies -> ال hobbies (v1.3; False = v1.2 behaviour)
    alef: bool = True            # أ إ آ ٱ -> ا
    ya: bool = True              # ى -> ي
    ta_marbuta: bool = True      # ة -> ه
    hamza_carriers: bool = False  # ؤ -> و, ئ -> ي  (off: more aggressive, undecided)
    lowercase: bool = True
    collapse_repeats: bool = False  # off: repeats are real tokens in spontaneous speech


# Primary (frozen once the asterisk audit is complete)
ARZEN_V1 = NormConfig()
# Sensitivity profiles: report these as secondary analyses, not as the headline.
ARZEN_LIGHT = replace(ARZEN_V1, name="arzen_light", ya=False, ta_marbuta=False)
ARZEN_V1_2 = replace(ARZEN_V1, name="arzen_v1.2", script_split=False)  # the rule before 2026-12-20
ARZEN_JOIN_CLITICS = replace(ARZEN_V1, name="arzen_join_clitics", plus="join", script_split=False)
ARZEN_STRIP_ASTERISK = replace(ARZEN_V1, name="arzen_strip_asterisk", asterisk="strip")
ARZEN_KEEP_TAGS = replace(ARZEN_V1, name="arzen_keep_tags", drop_tags=frozenset())
ARZEN_COLLAPSE = replace(ARZEN_V1, name="arzen_collapse_repeats", collapse_repeats=True)

# ---------------------------------------------------------------- constants
_INVISIBLE = re.compile(
    "[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff\ue000-\uf8ff]"
)
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
# Arabic harakat, superscript alef, Quranic marks, and tatweel
_DIACRITICS = re.compile("[\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")
_TAG_RE = re.compile(r"\[([\w\- ]{1,40})\]", re.UNICODE)
_PLUS_RE = re.compile(r"(?<=\S)\+(?=\S)")
# Boundary between an Arabic and a Latin letter (applied after diacritics are removed)
_SCRIPT_RE = re.compile(r"(?<=[\u0621-\u064a])(?=[A-Za-z])|(?<=[A-Za-z])(?=[\u0621-\u064a])")
# Acronym dots between single letters: U.S.A. -> USA
_ACRONYM_DOT = re.compile(r"(?<=\b[^\W\d_])\.(?=[^\W\d_]\b)")
_APOS = str.maketrans({"\u2019": "'", "\u2018": "'", "`": "'", "\u00b4": "'", "\u02bc": "'"})
_PERSIAN = str.maketrans({"ک": "ك", "ی": "ي", "ې": "ي"})


def _letters(cfg: NormConfig) -> dict:
    m = {}
    if cfg.alef:
        m.update({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"})
    if cfg.ya:
        m["ى"] = "ي"
    if cfg.ta_marbuta:
        m["ة"] = "ه"
    if cfg.hamza_carriers:
        m.update({"ؤ": "و", "ئ": "ي"})
    return str.maketrans(m)


def _clean_chars(s: str, cfg: NormConfig) -> str:
    """Replace punctuation/symbols with spaces, with a few guarded exceptions."""
    out, n = [], len(s)
    for i, ch in enumerate(s):
        prev = s[i - 1] if i else ""
        nxt = s[i + 1] if i + 1 < n else ""
        cat = unicodedata.category(ch)
        if cat[0] in "LNM":
            out.append(ch)
        elif ch == "'" and prev.isalpha() and nxt.isalpha():
            out.append(ch)                      # don't, it's
        elif ch in ".," and prev.isdigit() and nxt.isdigit():
            out.append(ch)                      # 3.5
        elif ch == "%" and prev.isdigit():
            out.append(ch)                      # 50%
        elif ch == "*" and cfg.asterisk == "keep":
            out.append(ch)
        elif ch == "+" and cfg.plus == "keep":
            out.append(ch)
        else:
            out.append(" ")                     # hyphen, slash, quotes, ، ؟ ...
    return "".join(out)


def _normalize_segment(s: str, cfg: NormConfig) -> str:
    # 4. markers (before punctuation removal, so they are still visible)
    if cfg.asterisk == "strip":
        s = s.replace("*", "")
    elif cfg.asterisk == "split":
        s = s.replace("*", " ")
    if cfg.plus == "join":
        s = _PLUS_RE.sub("", s)
    elif cfg.plus == "split":
        s = _PLUS_RE.sub(" ", s)
    # 5-6. Arabic orthography
    s = _DIACRITICS.sub("", s)
    s = s.translate(_PERSIAN).translate(_letters(cfg))
    if cfg.script_split:
        s = _SCRIPT_RE.sub(" ", s)
    # 7. case (Latin only; Arabic has no case)
    if cfg.lowercase:
        s = s.lower()
    # 8. punctuation
    s = _ACRONYM_DOT.sub("", s)
    s = s.translate(_APOS)
    return _clean_chars(s, cfg)


def normalize(text: str, cfg: NormConfig = ARZEN_V1) -> str:
    """Normalize a reference OR a model hypothesis. Idempotent."""
    if text is None:
        return ""
    s = unicodedata.normalize("NFKC", str(text))
    s = _INVISIBLE.sub("", s)
    s = s.translate(_DIGITS)

    # 3. split on bracket tags; even indices = text, odd indices = tag content
    parts = _TAG_RE.split(s)
    tokens: list[str] = []
    for i, part in enumerate(parts):
        if i % 2 == 0:
            tokens.append(_normalize_segment(part, cfg))
        else:
            label = "_".join(part.split())
            if label.upper() in cfg.drop_tags:
                tokens.append(" ")
            else:
                tokens.append(f" [{label.lower()}] ")
    out = " ".join("".join(tokens).split())

    if cfg.collapse_repeats:
        dedup: list[str] = []
        for w in out.split():
            if not dedup or dedup[-1] != w:
                dedup.append(w)
        out = " ".join(dedup)
    return out


# ------------------------------------------------------------------ audit
def marker_inventory(texts: Iterable[str], context: int = 12) -> dict:
    """Run on TRAIN transcripts to document marker conventions before freezing.

    Returns tag counts, '*' contexts, and '+' token samples so a human can
    decide what the markers mean. Does not modify anything.
    """
    tags: Counter = Counter()
    star_ctx: Counter = Counter()
    star_examples: list[str] = []
    plus_tokens: Counter = Counter()
    for t in texts:
        t = unicodedata.normalize("NFKC", t or "")
        tags.update(m.upper() for m in _TAG_RE.findall(t))
        for m in re.finditer(r"\*", t):
            a, b = m.start(), m.end()
            left = "START" if a == 0 else ("SPACE" if t[a - 1].isspace() else "ATTACHED")
            right = "END" if b == len(t) else ("SPACE" if t[b].isspace() else "ATTACHED")
            star_ctx[(left, right)] += 1
            if len(star_examples) < 40:
                star_examples.append(t[max(0, a - context): b + context])
        for tok in t.split():
            if "+" in tok:
                plus_tokens[tok] += 1
    return {
        "tags": tags,
        "asterisk_position_counts": star_ctx,   # (left, right) -> count
        "asterisk_examples": star_examples,
        "plus_tokens": plus_tokens,
    }
