"""Hand-worked checks for evaluation/metrics.py. Run: python evaluation/test_metrics.py
These are code-verification tests on artificial strings, not ASR results."""
import sys
from pathlib import Path

import jiwer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import (COUNT_FIELDS, bootstrap, corpus_metrics, find_terms,  # noqa: E402
                     load_terms, utterance_counts)


def T(*terms):
    return sorted({tuple(t.split()) for t in terms})


def test_find_terms_longest_first_no_overlap():
    toks = "the software development team and software".split()
    hits = find_terms(toks, T("software", "software development"))
    assert [(s, e) for s, e, _ in hits] == [(1, 3), (5, 6)], hits


def test_wer_cer_match_jiwer():
    ref, hyp = "انا بحب ال+weekends جدا", "انا بحب ال weekend جدا قوي"
    c = utterance_counts(ref, hyp, [])
    # normalised ref: انا بحب ال weekends جدا (5 words, + split)
    r, h = "انا بحب ال weekends جدا", "انا بحب ال weekend جدا قوي"
    assert c["ref_words"] == 5 and c["word_errors"] == 2          # 1 sub + 1 ins
    assert abs(c["word_errors"] / c["ref_words"] - jiwer.wer(r, h)) < 1e-12
    assert abs(c["char_errors"] / c["ref_chars"] - jiwer.cer(r, h)) < 1e-12


def test_english_tokens_bag():
    c = utterance_counts("الmeeting بتاع ال project و ال deadline", "ال meeting بتاع project project", [])
    # ref eng: meeting ('الmeeting' is split where the script changes, v1.3), project, deadline
    assert c["eng_ref"] == 3
    # hyp eng: meeting, project, project
    assert c["eng_hyp"] == 3
    # matches: meeting, project x1
    assert c["eng_tp"] == 2


def test_terms_recall_precision_false_insertions():
    terms = T("pixhawk", "software development", "uav")
    ref = "عندنا pixhawk و software development مع uav"
    hyp = "عندنا pixhawk pixhawk و software مع uav"
    c = utterance_counts(ref, hyp, terms)
    assert (c["term_ref"], c["term_hyp"], c["term_tp"], c["term_fi"]) == (3, 3, 2, 1)
    # non-term: ref minus terms = عندنا و مع ; hyp minus terms = عندنا و software مع -> 1 insertion
    assert (c["nonterm_ref_words"], c["nonterm_errors"]) == (3, 1)


def test_list_false_insertions_only_count_listed_terms():
    ctx = T("ardupilot", "gps")
    c = utterance_counts("الطياره فيها gps", "الطياره فيها ardupilot gps", [], ctx)
    assert (c["list_ref"], c["list_hyp"], c["list_fi"]) == (1, 2, 1)
    assert c["term_fi"] == 0                       # not in evaluation set
    assert c["nonterm_errors"] == 0                # listed terms masked on both sides


def test_terms_are_normalised():
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write("# comment\nPixHawk\nSoftware-Development\n\n")
    assert load_terms(Path(f.name)) == T("pixhawk", "software development")


def test_touching_scripts_are_split():
    from normalize import ARZEN_V1_2, normalize
    assert normalize("الhobbies بتاعتي") == normalize("ال+hobbies بتاعتي") == "ال hobbies بتاعتي"
    assert normalize("بالstage", ARZEN_V1_2) == "بالstage"
    assert normalize("part2 و3 students'") == normalize("part2 و3 students'", ARZEN_V1_2)
    c = utterance_counts("ال+hobbies بتاعتي", "الhobbies بتاعتي", T("hobbies"))
    assert (c["term_tp"], c["word_errors"]) == (1, 0)


def test_corpus_is_ratio_of_sums_and_bootstrap_brackets_point():
    rows = [utterance_counts("a b c d", "a b x d", []), utterance_counts("a b", "", [])]
    U = np.array([[r[f] for f in COUNT_FIELDS] for r in rows], dtype=float)
    assert abs(corpus_metrics(U)["wer"] - 3 / 6) < 1e-12        # (1 + 2) / (4 + 2)
    res = bootstrap(U, 200, 0)
    lo, hi = res["wer"]["ci95"]
    assert lo <= res["wer"]["value"] <= hi
    paired = bootstrap(U, 200, 0, U)                            # system vs itself
    assert paired["wer"]["value"] == 0 and paired["wer"]["ci95"] == [0.0, 0.0]


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"{len(tests)} tests passed")
