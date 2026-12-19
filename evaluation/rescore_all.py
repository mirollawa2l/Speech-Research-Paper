"""
Score every saved hypothesis file with the current normalisation, in one table.
Needs the model outputs in ../outputs (not committed). Takes about a minute.

  python evaluation/rescore_all.py        -> results/rescored_v1.3/{scores,paired}.csv
"""
import csv
import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "outputs"
DST = ROOT / "results/rescored_v1.3"
L = ROOT / "lists/dev_terms_v1"
SIR, WH = OUT / "sirocco_dev_terms", OUT / "whisper_mirolla"
W_E1 = WH / "E1_98.json"          # the 98 terms Whisper was actually given in E1

jobs = []                          # model, condition, weight, set, hyps, lists


def add(model, cond, weight, hyps, lists=None, data="dev_terms_v1"):
    jobs.append((model, cond, weight, data, Path(hyps), lists))


def e_list(c):
    return L / f"{c}.json" if c != "E0" else None


add("sirocco", "E0", "", SIR / "e5/hyps/E0_beam.tsv")
for p in sorted((SIR / "e5/hyps").glob("E[123]_w*.tsv")) + sorted((SIR / "e4/hyps").glob("*.tsv")):
    c, w = p.stem.rsplit("_w", 1)
    add("sirocco", c, w, p, e_list(c))
add("sirocco", "E0", "", OUT / "sirocco_dev_full/hyps/E0.tsv", None, "dev_full")
for w in ("10", "4"):
    add("sirocco", "E1", w, OUT / f"sirocco_dev_full/hyps/E1_w{w}.tsv", OUT / "E1_dev_full.json", "dev_full")
for c, f in (("E0", "E0_beam"), ("E1", "E1_w10"), ("E2", "E2_w10"), ("E3", "E3_w10")):
    add("metro (trained on ArzEn)", c, "" if c == "E0" else "10", OUT / f"metro_dev_terms/hyps/{f}.tsv", e_list(c))
for c in ("E0", "E1", "E2", "E3"):
    add("whisper-large-v3", c, "", WH / f"hyps/{c}.tsv", W_E1 if c == "E1" else e_list(c))
for p in sorted((WH / "e4/hyps").glob("*.tsv")):
    add("whisper-large-v3", p.stem, "", p, e_list(p.stem))


def run(args):
    q = subprocess.run([sys.executable, str(ROOT / "evaluation/metrics.py"), *map(str, args)], cwd=ROOT,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if q.returncode:
        raise RuntimeError(" ".join(map(str, args)) + "\n" + q.stderr[-600:])


def common(data):
    return ["--refs", ROOT / f"manifests/{data}.tsv", "--terms", ROOT / "lexicon/terms_rare_v1.txt", "--cluster", "rec_id"]


M = ("wer", "cer", "nonterm_wer", "eng_recall", "term_recall", "term_precision")


def score(i):
    model, cond, w, data, hyps, lists = jobs[i]
    out = Path(TMP) / f"s{i}"
    run(["score", *common(data), "--hyps", hyps, *(["--lists", lists] if lists else []), "--out", out])
    d = json.loads(Path(f"{out}.json").read_text(encoding="utf-8"))
    row = dict(model=model, condition=cond, weight=w, data=data)
    for k in M:
        row[k] = f"{100 * d['metrics'][k]['value']:.2f}"
        row[k + "_ci"] = "{:.1f} to {:.1f}".format(*(100 * x for x in d["metrics"][k]["ci95"]))
    return {**row, **{k: d["totals"][k] for k in ("term_tp", "term_ref", "term_fi", "list_fi")},
            "normalisation": d["meta"]["normalisation"]}


def compare(pair):
    n, a, b = pair
    (ma, ca, wa, data, ha, la), (_, cb, wb, _, hb, lb) = jobs[a], jobs[b]
    out = Path(TMP) / f"c{n}"
    run(["compare", *common(data), "--a", ha, "--b", hb, *(["--lists-a", la] if la else []),
         *(["--lists-b", lb] if lb else []), "--out", out])
    d = json.loads(Path(f"{out}.json").read_text(encoding="utf-8"))["difference_b_minus_a"]
    row = dict(model=ma, data=data, a=f"{ca} {wa}".strip(), b=f"{cb} {wb}".strip())
    for k, s in (("wer", 100), ("term_recall", 100), ("term_precision", 100), ("term_fi_per_1k", 1)):
        row[k] = f"{s * d[k]['value']:+.2f}"
        row[k + "_ci"] = "{:.2f} to {:.2f}".format(*(s * x for x in d[k]["ci95"]))
    return row


def write(name, rows):
    with open(DST / name, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def find(model, cond, w="", data="dev_terms_v1"):
    return next(i for i, j in enumerate(jobs) if j[0] == model and j[1:4] == (cond, w, data))


if __name__ == "__main__":
    S, ME, W = "sirocco", "metro (trained on ArzEn)", "whisper-large-v3"
    P = [(find(S, "E0"), find(S, c, w)) for c in ("E1", "E2", "E3") for w in ("4", "10")]
    P += [(find(S, "E2", w), find(S, "E1", w)) for w in ("4", "10")]
    P += [(find(S, c, "10"), find(S, c, w)) for c in ("E1", "E2") for w in ("4", "20")]
    P += [(find(S, "E4own_k4", w), find(S, f"E4own_k{k}", w)) for w in ("4", "10") for k in (64, 128, 256, 500)]
    P += [(find(S, "E0"), find(S, "E4_k64_rel0", "10"))]
    P += [(find(S, "E0", "", "dev_full"), find(S, "E1", w, "dev_full")) for w in ("10", "4")]
    P += [(find(ME, "E0"), find(ME, c, "10")) for c in ("E1", "E2", "E3")]
    P += [(find(W, "E0"), find(W, c)) for c in ("E1", "E2", "E3", "E4_k4_rel0", "E4_k8_rel0", "E4_k16_rel0")]
    P += [(find(W, f"E4_k{k}_rel0"), find(W, f"E4_k{k}_rel100")) for k in (4, 8)]
    DST.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as TMP, ThreadPoolExecutor(8) as ex:
        scores = list(ex.map(score, range(len(jobs))))
        paired = list(ex.map(compare, [(n, a, b) for n, (a, b) in enumerate(P)]))
    key = lambda r: (r["model"], r["data"], re.sub(r"\d+", lambda m: m[0].zfill(4), r["condition"]), int(r["weight"] or 0))
    write("scores.csv", sorted(scores, key=key))
    write("paired.csv", paired)
    print(len(scores), "scored,", len(paired), "paired comparisons ->", DST)
