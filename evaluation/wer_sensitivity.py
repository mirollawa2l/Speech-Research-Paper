"""
WER / CER of one hypothesis file under several normalisations, for context next to
published ArzEn results (which use other text clean-up). Not a replacement for metrics.py.

  python evaluation/wer_sensitivity.py --refs manifests/dev_full.tsv --hyps E0.tsv E1.tsv [--out x.json]

Profiles (the same one is applied to references and hypotheses):
  project      arzen_v1.2, the project default ("+" splits)
  split_script project + a space between touching Arabic and Latin letters
  join         "+" joins the article to the English word, as in many raw transcripts
  minimal      join, no alef / ya / ta marbuta unification: case, diacritics, punctuation, tags only
"""
import argparse
import csv
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize import ARZEN_V1, normalize  # noqa: E402

JOINT = re.compile(r"(?<=[\u0621-\u0652])(?=[A-Za-z])|(?<=[A-Za-z])(?=[\u0621-\u0652])")
JOIN = replace(ARZEN_V1, plus="join")
PROFILES = {
    "project": lambda s: normalize(s),
    "split_script": lambda s: JOINT.sub(" ", normalize(s)),
    "join": lambda s: normalize(s, JOIN),
    "minimal": lambda s: normalize(s, replace(JOIN, alef=False, ya=False, ta_marbuta=False)),
}


def read(p, col):
    with open(p, encoding="utf-8", newline="") as f:
        return {r["utt_id"]: r[col] for r in csv.DictReader(f, delimiter="\t")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refs", required=True, type=Path)
    ap.add_argument("--hyps", required=True, nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    refs, res = read(a.refs, "ref_raw"), {}
    for h in a.hyps:
        hyp = read(h, "hyp_raw")
        if missing := set(refs) - set(hyp):
            sys.exit(f"{h}: {len(missing)} utterances missing")
        for name, f in PROFILES.items():
            R, H = [f(refs[u]).split() for u in refs], [f(hyp[u]).split() for u in refs]
            w = sum(Levenshtein.distance(x, y) for x, y in zip(R, H)) / sum(map(len, R))
            c = sum(Levenshtein.distance(" ".join(x), " ".join(y)) for x, y in zip(R, H)) / sum(len(" ".join(x)) for x in R)
            res.setdefault(h.stem, {})[name] = {"wer": round(100 * w, 2), "cer": round(100 * c, 2), "ref_words": sum(map(len, R))}
            print(f"{h.stem:12s} {name:13s} WER {100*w:6.2f}  CER {100*c:6.2f}  words {sum(map(len, R))}")
    if a.out:
        a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
