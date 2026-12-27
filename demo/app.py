"""
Demo: contextual biasing for Egyptian Arabic-English speech with a term list.

Upload or record speech, give a list of technical terms, and compare Sirocco's
transcript without and with the list. It uses the same model, decoder and
settings as the experiments in this repo:
  - model: AI71ai/Sirocco-ASR-v1 (encoder + CTC head only), as ctc/dump_sirocco_logits.py
  - decoder: pyctcdecode beam search, no LM, beam 100, hotword weight 10 by default,
    case variants boosted, as ctc/decode_hotwords.py (--case-variants)

The model runs once per recording; changing the list or the strength only
re-runs the decoder, which takes about a second.

  python demo/app.py            # http://127.0.0.1:7860
  python demo/app.py --share    # also a temporary public link (open while this runs)
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ctc"))
sys.path.insert(0, str(ROOT / "dataset"))
from decode_hotwords import _fast_hotwords, expand  # noqa: E402

REPO = "AI71ai/Sirocco-ASR-v1"
REVISION = "c3abe7b714b0ae525bee8271d4f779ea961924e6"
KEEP = re.compile(r"[▁A-Za-z0-9.,?!'%:\-\u0600-\u06ff]+")   # same stored columns as the experiments
SR = 16000
CHUNK_S = 30
BEAM = dict(beam_width=100, beam_prune_logp=-10.0, token_min_logp=-5.0)
LATIN = re.compile(r"[A-Za-z][A-Za-z']*")
TERMS_FILE = ROOT / "lexicon/terms_rare_v1.txt"
FULL_LIST = [l.strip() for l in TERMS_FILE.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]


class Sirocco:
    def __init__(self, device: str) -> None:
        from transformers import AutoModelForSpeechSeq2Seq
        from pyctcdecode import build_ctcdecoder
        logging.getLogger("pyctcdecode").setLevel(logging.ERROR)
        self.device = device
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            REPO, revision=REVISION, trust_remote_code=True, device_map=device).eval()
        self.proc = self.model._processor()
        self.head = self.model.ctc_head
        pieces = self.proc.tokenizer.convert_ids_to_tokens(list(range(self.head.blank)))
        cols = [self.head.blank] + [i for i, p in enumerate(pieces) if KEEP.fullmatch(p or "")]
        self.cols = torch.tensor(cols, device=device)
        self.dtype = next(self.model.model.parameters()).dtype
        _fast_hotwords()
        self.decoder = build_ctcdecoder(labels=[""] + [pieces[i] for i in cols[1:]])
        self.cache: dict[str, np.ndarray] = {}

    @torch.inference_mode()
    def logprobs(self, audio: np.ndarray) -> np.ndarray:
        out = []
        for k in range(0, len(audio), CHUNK_S * SR):        # CTC frames of consecutive chunks can be joined
            clip = audio[k:k + CHUNK_S * SR]
            if len(clip) < SR // 10:
                continue
            f = self.proc.feature_extractor([clip], sampling_rate=SR, return_tensors="pt")
            enc = self.model.model.encoder(f["input_features"].to(self.device, self.dtype),
                                           attention_mask=f["attention_mask"].to(self.device))
            logits = self.head(enc.last_hidden_state.to(self.head.out.weight.dtype), enc.attention_mask, False, False)[0]
            lp = logits[: int(enc.attention_mask[0].sum())].float().log_softmax(-1)
            out.append(lp[:, self.cols].cpu().numpy().astype(np.float16))   # float16, as the saved experiment logits
        if not out:
            raise ValueError("The recording is too short.")
        return np.concatenate(out)

    def decode(self, lp: np.ndarray, terms: list[str], weight: float) -> str:
        hot = [f for t in terms for f in expand(t, True, False)]
        return self.decoder.decode(lp.astype(np.float32), hotwords=hot or None, hotword_weight=weight, **BEAM).strip()


def load_audio(path: str) -> np.ndarray:
    import librosa
    x, _ = librosa.load(path, sr=SR, mono=True)
    return x.astype(np.float32)


def parse_terms(text: str) -> list[str]:
    terms = [t.strip() for t in re.split(r"[,\n]", text or "") if t.strip()]
    return list(dict.fromkeys(terms))


def highlight(text: str, terms: list[str]) -> list[tuple[str, str | None]]:
    """Split a transcript into pieces: listed terms, other English words, and the rest."""
    listed = {w.lower() for t in terms for w in t.split()}
    out, last = [], 0
    for m in LATIN.finditer(text):
        if m.start() > last:
            out.append((text[last:m.start()], None))
        out.append((m.group(), "listed term" if m.group().lower() in listed else "English"))
        last = m.end()
    if last < len(text):
        out.append((text[last:], None))
    return out


def found_terms(text: str, terms: list[str]) -> set[str]:
    words = {w.lower() for w in LATIN.findall(text)}
    return {t for t in terms if all(w.lower() in words for w in t.split())}


# Dev clips where the saved experiment decodes show the effect clearly (picked from outputs/sirocco_dev_terms):
# the correct list recovers terms, and the full list inserts terms that were not said.
EXAMPLES = [
    "S06-C03-R06_095217-096187",   # cs, lectures, tutorials; full list adds "tutorial"
    "S01-C03-R01_023140-023611",   # bachelor project
    "S13-C03-R13_045536-046598",   # knight; full list adds "batman"
    "S38-C03-R38_022190-022597",   # control clip, no listed term said; full list adds "elon", "tracker"
]


def example_clips() -> list[dict]:
    """The example dev clips with the lists used in the experiments, if the corpus is next to the repo."""
    corpus = ROOT.parent / "ArzEn_SpeechCorpus_1.0"
    manifest = ROOT / "manifests/dev_terms_v1.tsv"
    if not corpus.exists():
        return []
    from make_manifest import cut_clips, read_manifest
    lists = {e: json.loads((ROOT / f"lists/dev_terms_v1/{e}.json").read_text(encoding="utf-8")) for e in ("E2", "E3")}
    by_id = {r["utt_id"]: r for r in read_manifest(manifest, corpus)}
    rows = [by_id[u] for u in EXAMPLES if u in by_id]
    tmp = Path(tempfile.gettempdir()) / "arzen_demo"
    tmp.mkdir(exist_ok=True)
    import soundfile as sf
    out = []
    for u, clip in cut_clips(rows):
        wav = tmp / f"{u['utt_id']}.wav"
        if not wav.exists():
            sf.write(wav, clip, SR)
        out.append(dict(wav=str(wav), ref=u["ref_raw"], correct=lists["E2"][u["utt_id"]], irrelevant=lists["E3"][u["utt_id"]]))
    return out


def build_ui(asr: Sirocco, examples: list[dict]):
    import gradio as gr

    def run(path, terms_text, weight):
        if not path:
            raise gr.Error("Upload or record some speech first.")
        t0 = time.time()
        if path not in asr.cache:
            asr.cache.clear()
            asr.cache[path] = asr.logprobs(load_audio(path))
        lp = asr.cache[path]
        t1 = time.time()
        terms = parse_terms(terms_text)
        base = asr.decode(lp, [], 0)
        biased = asr.decode(lp, terms, weight) if terms else base
        t2 = time.time()
        fb, fl = found_terms(base, terms), found_terms(biased, terms)
        gained, lost = sorted(fl - fb), sorted(fb - fl)
        new_listed = [w for w in LATIN.findall(biased) if w.lower() in {x.lower() for t in terms for x in t.split()}]
        summary = (f"**{len(terms)} listed term{'s' if len(terms) != 1 else ''}**, strength {weight:g}. "
                   f"Listed terms in the output: {len(fb)} without the list, **{len(fl)} with it**.\n\n"
                   f"- Gained with the list: {', '.join(gained) if gained else 'none'}\n"
                   f"- Lost with the list: {', '.join(lost) if lost else 'none'}\n\n"
                   f"A gained term is only right if it was actually said; compare with what you hear (or the reference below).\n\n"
                   f"<small>Model {t1 - t0:.1f} s ({asr.device}), decoding {t2 - t1:.1f} s. "
                   f"Listed words written with the list: {len(new_listed)}.</small>")
        return highlight(base, terms), highlight(biased, terms), summary

    colors = {"listed term": "#2e9d5b", "English": "#4a78c2"}
    with gr.Blocks(title="Selective contextual biasing demo") as ui:
        gr.Markdown(
            "# Selective contextual biasing for Arabic-English speech\n"
            "Give Sirocco a list of technical terms and see how its transcript changes. "
            "Our experiments found that **a short list of the right terms helps a lot, while long or irrelevant lists "
            "mostly add wrongly inserted terms**. Try the example buttons to see it.\n\n"
            "Model: Sirocco-ASR-v1 (CTC head), beam search with hotword boosting (pyctcdecode). Inference only, no training.")
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Speech (Egyptian Arabic, with English words)")
                terms = gr.Textbox(lines=5, label="Term list (one per line, or separated by commas)",
                                   placeholder="e.g.\nmachine learning\ndeadline\nbackend")
                with gr.Row():
                    full = gr.Button("Load the full 603-term list")
                    clear = gr.Button("Clear the list")
                weight = gr.Slider(0, 40, value=10, step=1, label="Boost strength (hotword weight; 10 = our setting)")
                go = gr.Button("Transcribe", variant="primary")
            with gr.Column():
                out0 = gr.HighlightedText(label="Without the list", color_map=colors, combine_adjacent=False)
                out1 = gr.HighlightedText(label="With the list", color_map=colors, combine_adjacent=False)
                info = gr.Markdown()
                ref = gr.Textbox(label="Reference transcript (example clips only)", interactive=False)
        full.click(lambda: "\n".join(FULL_LIST), outputs=terms)
        clear.click(lambda: "", outputs=terms)
        go.click(run, [audio, terms, weight], [out0, out1, info])

        if examples:
            gr.Markdown("### Examples from the ArzEn dev set\nPick a clip, then a list, then Transcribe.")
            for i, ex in enumerate(examples, 1):
                with gr.Row():
                    gr.Markdown(f"**Clip {i}**: listed terms said: {', '.join(ex['correct']) or 'none (control clip)'}")
                    b1 = gr.Button("Correct terms", size="sm")
                    b2 = gr.Button("Irrelevant terms", size="sm")
                    b3 = gr.Button("Full 603-term list", size="sm")
                b1.click(lambda ex=ex: (ex["wav"], "\n".join(ex["correct"]), ex["ref"]), outputs=[audio, terms, ref])
                b2.click(lambda ex=ex: (ex["wav"], "\n".join(ex["irrelevant"]), ex["ref"]), outputs=[audio, terms, ref])
                b3.click(lambda ex=ex: (ex["wav"], "\n".join(FULL_LIST), ex["ref"]), outputs=[audio, terms, ref])
        audio.upload(lambda: "", outputs=ref)
        gr.Markdown("<small>Green: a word from your list. Blue: another English word. "
                    "Only words the model already considers possible can be boosted, so a list cannot add a term that was not said "
                    "unless the audio is close to it.</small>")
    return ui


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--share", action="store_true", help="also create a temporary public link")
    ap.add_argument("--cpu", action="store_true", help="run the model on the CPU (slow)")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    print(f"Loading Sirocco on {device} ...", flush=True)
    asr = Sirocco(device)
    examples = example_clips()
    print(f"{len(examples)} example clips", flush=True)
    build_ui(asr, examples).launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
