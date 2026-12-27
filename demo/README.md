# Demo app: contextual biasing with a term list

A web page where you give Sirocco speech and a list of technical terms, and see its transcript **without and with the list**, side by side. Listed terms are shown in green, other English words in blue.

It uses the same model, decoder and settings as our CTC experiments:

| | Setting |
|---|---|
| Model | `AI71ai/Sirocco-ASR-v1`, revision `c3abe7b7`, encoder + CTC head only |
| Decoder | pyctcdecode 0.5.0, beam 100, no language model |
| Term boosting | hotword weight 10 by default (slider 0-40); capitalised forms boosted too |

Checked: on saved dev logits, the app's decoder gives the same transcripts as the experiments (24/24 clips each for no list, correct terms and full list).

The model runs once per recording. Changing the list or the strength only reruns the decoder, which takes about a second.

## Examples
If the ArzEn corpus is next to the repo (`../ArzEn_SpeechCorpus_1.0`), the page shows four dev clips. Each has three buttons: **correct terms**, **irrelevant terms** and **the full 603-term list**. They show our findings:
- the correct terms recover missed terms;
- irrelevant terms change nothing;
- the full list sometimes inserts terms that were not said (clip 4 is a control clip with no listed term).

Without the corpus the page still works; upload or record your own speech.

## Run it
Needs an NVIDIA GPU with about 5 GB free (or `--cpu`, much slower) and about 4 GB of disk for the model.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/Mac: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r demo/requirements.txt
pip install --no-deps pyctcdecode==0.5.0 pygtrie==2.6.2
python demo/app.py            # open http://127.0.0.1:7860
python demo/app.py --share    # also a temporary public link, valid while the app runs
```

pyctcdecode is installed with `--no-deps` because it asks for an old numpy that it does not need.

The first start downloads the model from Hugging Face. The model licence is CC BY-NC 4.0 (non-commercial use only).
