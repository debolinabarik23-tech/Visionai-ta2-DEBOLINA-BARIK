# VisionCaption AI – Image Caption Generator

An end-to-end web application that describes images in natural language.
A React dashboard uploads an image to a Flask API, which runs a **pretrained BLIP** vision-language
model (PyTorch + Hugging Face Transformers) and returns real, model-generated captions.

> Computer Vision + Deep Learning + Natural Language Processing — Computer Science Engineering project.

---

## Contents

1. [Verification status (read first)](#1-verification-status-read-first)
2. [Introduction, problem statement, objectives](#2-introduction-problem-statement-objectives)
3. [Technology stack](#3-technology-stack)
4. [System architecture and workflow](#4-system-architecture-and-workflow)
5. [Project structure](#5-project-structure)
6. [Installation](#6-installation)
7. [Running the project](#7-running-the-project)
8. [Using the application](#8-using-the-application)
9. [Model explanation](#9-model-explanation)
10. [Dataset information](#10-dataset-information)
11. [Fine-tuning (optional)](#11-fine-tuning-optional)
12. [Evaluation methodology](#12-evaluation-methodology)
13. [API reference](#13-api-reference)
14. [Source-code walkthrough (for your demonstration)](#14-source-code-walkthrough)
15. [Testing](#15-testing)
16. [Troubleshooting](#16-troubleshooting)
17. [Viva questions and answers](#17-viva-questions-and-answers)
18. [Future enhancements](#18-future-enhancements)

---

## 1. Verification status (read first)

| Area | Status |
|---|---|
| Backend API, validation, history, streaming stages, social captions, feature cache | **Tested** – 57 automated tests pass (offline, tiny random model) |
| Frontend (all pages, upload, processing stages, Social Caption Studio, customise/regenerate, copy buttons, history dialog and persistence, TXT download, mobile) | **Tested** in headless Chromium – 50 browser checks pass |
| Social captions written by an external LLM | **Tested only with a mocked HTTP call** – no API key or network was available; try it once with your own key |
| Inference code path (preprocess → ViT encoder → decoder → `generate()`) | **Tested** with a tiny, *randomly initialised* BLIP-architecture model |
| Dataset loading, splitting, training loop, checkpoint saving, evaluation | **Tested** on a small synthetic Flickr8k-format dataset with the tiny model |
| BLEU computation | **Tested** on known sentences |
| **Caption quality of the real pretrained BLIP weights** | **Not verified by the author** |
| METEOR | Code written; **not verified** (WordNet could not be downloaded in the build environment) |
| Fine-tuning on real COCO/Flickr data | **Not run** (no datasets or GPU available) |

**Why:** the environment where this project was built could not reach `huggingface.co`, so the real
~1 GB BLIP weights could not be downloaded there. On your own computer they download automatically
on first use. Please do the 2-minute **first-run check** in [section 7.3](#73-first-run-check) before
presenting. The tiny test model produces meaningless word salad by design – it only proves the code
runs; it is *not* a captioner.

The caption-style settings in `backend/model.py` (`STYLE_CONFIGS`) were therefore not tuned against
the real weights. If the "detailed" captions look repetitive on real images, adjust that dictionary (section 9.4).

---

## 2. Introduction, problem statement, objectives

**Introduction.** Image captioning generates a sentence that describes an image. It needs a vision
component (understand the picture) and a language component (write fluent text).

**Problem statement.** Images carry information that is invisible to search engines, screen readers
and text-based systems. Manually writing descriptions does not scale. The problem is to build a system
that automatically produces accurate, readable descriptions for arbitrary user images, and to make it
usable through a simple web interface.

**Objectives**

- Build a working web application that captions uploaded images using a real deep-learning model.
- Use pretrained BLIP for inference and provide a separate optional fine-tuning pipeline.
- Offer short, descriptive and detailed caption styles and alternative variations.
- Support MS COCO, Flickr8k and Flickr30k for training and evaluation.
- Evaluate captions against human references with BLEU and METEOR.
- Provide a clean, responsive dashboard with secure upload handling and meaningful errors.

---

## 3. Technology stack

| Layer | Technology |
|---|---|
| Frontend | React 19 (Vite), React Router, HTML, CSS, JavaScript |
| Backend | Python 3.10+, Flask, Flask-CORS |
| Deep learning | PyTorch |
| NLP / models | Hugging Face Transformers (`BlipForConditionalGeneration`, `BlipProcessor`) |
| Pretrained model | `Salesforce/blip-image-captioning-base` |
| Image processing | Pillow (decode, EXIF, validation), OpenCV (statistics, thumbnails) |
| Datasets | MS COCO, Flickr8k, Flickr30k |
| Evaluation | NLTK (BLEU, METEOR) |
| Testing | pytest, Playwright (browser) |

---

## 4. System architecture and workflow

```
┌──────────────────────┐   HTTP / JSON    ┌───────────────────────────────────────────┐
│  React dashboard     │ ───────────────► │  Flask API (backend/app.py)               │
│  upload · preview    │                  │   ├─ image_processing.py  validate, clean │
│  captions · history  │ ◄─────────────── │   ├─ model.py             BLIP inference  │
└──────────────────────┘                  │   └─ history.json         saved captions  │
                                          └───────────────────────┬───────────────────┘
                                                                  │ PyTorch
                                          ┌───────────────────────▼───────────────────┐
                                          │ BLIP:  ViT vision encoder → text decoder  │
                                          │ (weights from Hugging Face, cached locally)│
                                          └───────────────────────────────────────────┘
        Optional, offline:  dataset.py → train.py (fine-tune) → checkpoint → evaluate.py
```

**Request workflow**

1. User drops an image. The browser checks type and size, then `POST /api/upload`.
2. The server validates the real content (not just the extension), reads dimensions, computes OpenCV
   statistics, stores the file under a random name and returns an `upload_id` plus file info.
3. User presses **Generate Caption** → `POST /api/caption` with the `upload_id`.
4. The server preprocesses the image and runs BLIP three times (short / descriptive / detailed decoding).
5. The caption, timing and file info return as JSON; a thumbnail + captions are saved to history.
6. **Generate alternatives** repeats step 3 with sampling enabled. **Reset** deletes the temporary file.

---

## 5. Project structure

```
VisionCaption-AI/
├── backend/
│   ├── app.py                 Flask API (routes, error handling, history store)
│   ├── model.py               BLIP wrapper: loading, caption styles, model info
│   ├── image_processing.py    validation, secure temp storage, OpenCV helpers
│   ├── dataset.py             COCO / Flickr8k / Flickr30k loading, splits, PyTorch Dataset
│   ├── train.py               optional fine-tuning (+ validation, checkpoints)
│   ├── evaluate.py            BLEU / METEOR evaluation and comparison reports
│   ├── requirements.txt
│   └── tests/
│       ├── make_tiny_model.py tiny random BLIP for OFFLINE smoke tests (not a real captioner)
│       └── test_api.py        15 API tests
├── frontend/
│   ├── index.html · vite.config.js · package.json
│   └── src/
│       ├── main.jsx · App.jsx · api.js · context.jsx · styles.css
│       ├── components/        Sidebar, UploadCard, CaptionResults, Icons
│       └── pages/             Dashboard, Generate, History, Datasets, ModelInfo, About
├── tests/e2e/                 Playwright browser test + fixtures
├── uploads/                   temporary uploads only (auto-deleted)
├── checkpoints/               fine-tuned models are saved here
├── data/                      put downloaded datasets here (optional)
└── README.md
```

---

## 6. Installation

You need **Python 3.10+**, **Node.js 18+** and about **3 GB** free disk (PyTorch ≈ 1–2 GB, BLIP weights ≈ 1 GB).
An internet connection is needed once to download the BLIP weights.

### 6.1 Backend

```bash
cd VisionCaption-AI/backend
python -m venv .venv

# activate it
#   Windows (PowerShell):  .venv\Scripts\Activate.ps1
#   Windows (cmd):         .venv\Scripts\activate.bat
#   macOS / Linux:         source .venv/bin/activate

pip install -r requirements.txt
```

*No NVIDIA GPU?* The default `pip install torch` works on CPU. A smaller CPU-only build is available from
[pytorch.org/get-started](https://pytorch.org/get-started/locally/). *Have an NVIDIA GPU?* Use the CUDA command
from that page; the app detects CUDA automatically.

### 6.2 (Optional) pre-download the model

The first caption request otherwise pauses while ~1 GB downloads.

```bash
python -c "from transformers import BlipProcessor, BlipForConditionalGeneration as M; \
n='Salesforce/blip-image-captioning-base'; BlipProcessor.from_pretrained(n); M.from_pretrained(n); print('model cached')"
```

### 6.3 Frontend

```bash
cd VisionCaption-AI/frontend
npm install
```

### 6.4 (Optional) METEOR data

```bash
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
```

---

## 7. Running the project

### 7.1 Backend (terminal 1)

```bash
cd VisionCaption-AI/backend
python app.py
```

It listens on `http://127.0.0.1:5000` and loads the model in the background (`Model ready on cpu in …` appears in the log).
Config via environment variables: `VISIONCAPTION_MODEL` (Hub id or checkpoint folder), `PORT`, `HOST`,
`VISIONCAPTION_PRELOAD=0` (load lazily), `VISIONCAPTION_CORS`.

### 7.2 Frontend (terminal 2)

```bash
cd VisionCaption-AI/frontend
npm run dev
```

Open **http://localhost:5173**. The dev server forwards `/api/*` to Flask, so no CORS setup is needed.

*Single-server alternative:* `npm run build` in `frontend/`, then open **http://127.0.0.1:5000** – Flask serves the built UI.

### 7.3 First-run check

1. Open `http://127.0.0.1:5000/api/health` → expect `"model_loaded": true` (wait for the log line first).
2. In the UI, upload a real photo (e.g. a dog on grass) and press **Generate Caption**.
3. You should see three captions that plausibly describe the photo, for example
   “a dog sitting on the grass”. Try 3–4 different images and note any weak results for your report.
4. If something fails, the red message in the UI states why (see [Troubleshooting](#16-troubleshooting)).

---

## 8. Using the application

| Page | What it does |
|---|---|
| **Dashboard** | Overview, upload area, **Generate Caption** button, model/device/history stats, pipeline diagram |
| **Generate Caption** | Image preview with file info (dimensions, size, format, OpenCV brightness/sharpness); three caption styles with per-caption **Copy**; **Generate alternatives**; **Download TXT**; timing; **Reset** |
| **Caption History** | Thumbnails + captions of earlier runs; delete one or clear all |
| **Dataset Information** | COCO / Flickr8k / Flickr30k facts and how `dataset.py` prepares them |
| **Model Information** | Live model details (parameters, layers, device) and the decoding settings of each style |
| **About Project** | Problem statement, objectives, architecture, tech stack |

---

## 9. Model explanation

### 9.1 Pipeline

```
Image Input → Preprocessing → Vision Encoder → Feature Extraction → Language Decoder → Caption
```

| Step | In the code | What happens |
|---|---|---|
| Image input | `image_processing.load_rgb` | Decode, fix EXIF rotation, convert to RGB (PNG transparency on white) |
| Preprocessing | `BlipProcessor` (in `CaptionModel.caption`) | Resize to 384×384, rescale, normalise → `pixel_values` tensor |
| Vision encoder | `model.vision_model` (inside `generate`) | A Vision Transformer cuts the image into 16×16 patches and applies self-attention |
| Feature extraction | `image_embeds` | The encoder output: one vector per patch = the visual features |
| Language decoder | `model.text_decoder` | BERT-style decoder predicts the next word repeatedly; **cross-attention** lets each word look at `image_embeds` |
| Caption | `processor.batch_decode` | Token ids → text |

### 9.2 What is BLIP?

BLIP (Salesforce, 2022) is pretrained on large image-text collections. It uses *CapFilt*: a captioner writes synthetic
captions and a filter removes noisy ones, giving cleaner training data. The checkpoint used here,
`blip-image-captioning-base`, is fine-tuned for captioning on COCO.

### 9.3 Pretrained inference vs. fine-tuning

| | Pretrained inference | Fine-tuning |
|---|---|---|
| Where | the web app (`app.py`, `model.py`) | `train.py` |
| Weights | never change | updated on your dataset |
| Needs dataset / GPU | no | yes (GPU strongly recommended) |
| Output | captions | a new checkpoint in `checkpoints/` |

The web app **only** performs inference. To use a fine-tuned model: `VISIONCAPTION_MODEL=../checkpoints/blip-flickr8k/best python app.py`.

### 9.4 Caption styles and alternatives

All three styles use the **same weights**; they differ only in decoding settings (`STYLE_CONFIGS` in `model.py`):

| Style | Beams | Length | Notes |
|---|---|---|---|
| short | 3 | 3–14 new tokens | terse |
| descriptive | 5 | 8–40 | standard beam-search caption |
| detailed | 5 | 28–75 | forced minimum length, repetition penalty, no repeated 3-grams |

**Generate alternatives** switches to nucleus sampling (`top_p=0.9`, `temperature=0.9`), so each press can give a different
caption. BLIP-base was trained to write short captions, so “detailed” is a longer decoding of the same model, not a
different capability – state this honestly in your evaluation. Tune the numbers after looking at real outputs.

---

## 10. Dataset information

Nothing is downloaded automatically. Download a dataset yourself, extract it, and point `--root` at it.

| Dataset | Images | Captions/image | Size | Download |
|---|---|---|---|---|
| Flickr8k | 8,091 | 5 | ~1 GB | kaggle.com/datasets/adityajn105/flickr8k |
| Flickr30k | 31,783 | 5 | ~4.4 GB | kaggle.com/datasets/adityajn105/flickr30k |
| MS COCO | 123,287 | 5 | ~19 GB | cocodataset.org/#download |

**Start with Flickr8k** – it is small enough for a laptop or a free Colab GPU.

Expected layouts (details in the docstring of `dataset.py`):

```
Flickr8k   root/Images/*.jpg  + root/captions.txt            (Kaggle CSV: image,caption)
Flickr30k  root/Images/*.jpg  + root/captions.txt or results.csv
COCO       root/annotations/captions_train2017.json, captions_val2017.json
           root/train2017/*.jpg, root/val2017/*.jpg
```

Check a dataset before training:

```bash
python dataset.py --dataset flickr8k --root /path/to/flickr8k --inspect
```

`dataset.py` provides: caption loading → image-level train/validation/test splits (official Flickr8k split files and
COCO train/val are used when present, otherwise a seeded 80/10/10 split) → `CaptionDataset` (opens the image, applies the
BLIP processor, tokenizes the caption) → a collate function that masks padding with `-100`.

---

## 11. Fine-tuning (optional)

```bash
cd backend
python train.py --dataset flickr8k --root /path/to/flickr8k --epochs 3 --batch-size 8
python train.py --dataset flickr8k --root /path/to/flickr8k --max-images 500 --epochs 1   # quick trial
python train.py ... --freeze-vision      # train only the text decoder (less memory/time)
```

- **Loss:** next-token cross-entropy on caption tokens given the image; padding ignored.
- **Optimiser:** AdamW with linear warm-up/decay, gradient clipping, optional gradient accumulation, mixed precision on CUDA.
- **Validation:** mean validation loss after each epoch.
- **Checkpoints:** `last/` every epoch and `best/` (lowest validation loss), plus `splits.json` and `training_history.json`.

Fine-tuning the 250M-parameter model on CPU is very slow; use a GPU. On a small GPU lower `--batch-size` or use `--freeze-vision`.

---

## 12. Evaluation methodology

```bash
python evaluate.py --dataset flickr8k --root /path/to/flickr8k --max-samples 500 \
    --model Salesforce/blip-image-captioning-base ../checkpoints/blip-flickr8k/best \
    --splits ../checkpoints/blip-flickr8k/splits.json
```

1. Generate one caption (beam search, 5 beams) for each **test-split** image the model never trained on.
2. Compare each with its ~5 human reference captions after lower-casing and tokenizing.
3. **BLEU-1…4** – n-gram precision against all references (corpus level, smoothed). BLEU-4 around 0.3–0.4 is typical on COCO.
4. **METEOR** – unigram matching with stemming and WordNet synonyms; rewards paraphrases that BLEU misses.
5. Passing several `--model` values evaluates them on the **same images**, giving a pretrained-vs-fine-tuned comparison table.
6. `evaluation_report.json` stores every generated caption beside its references for qualitative analysis.

Limitations to mention: BLEU/METEOR measure overlap with specific references, not true correctness; a correct but differently
worded caption scores low. Report some examples manually as well.

---

## 13. API reference

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | service and model status |
| POST | `/api/upload` | multipart `image` → validates, stores temporarily → `{upload_id, info}` |
| DELETE | `/api/upload/<id>` | delete a temporary upload |
| POST | `/api/caption` | `image` file **or** `upload_id`; optional `styles` (`short,descriptive,detailed`), `variation` (`true/false`), `save_history` |
| POST | `/api/caption` + `social=true` | also returns `social` (Instagram/Facebook/LinkedIn/Aesthetic + hashtags); optional `tone`, `length`, `emoji` |
| POST | `/api/caption/stream` | same inputs, but answers with NDJSON lines of **real** pipeline events (`stage`: `model_load`, `preprocess`, `encode`, `decode`, `finalize`; then `caption`, then `done`) |
| POST | `/api/social` | JSON `{descriptions:{short,descriptive,detailed}, tone, length, emoji, platforms?, seed?}` → social captions only (BLIP is not involved) |
| GET | `/api/history` | saved captions with thumbnails and social captions |
| GET · PATCH | `/api/history/<id>` | read one entry / save regenerated captions or social captions |
| DELETE | `/api/history` · `/api/history/<id>` | clear all / delete one |
| GET | `/api/model-info` | model details and style settings |
| GET | `/api/datasets-info` | dataset documentation |

Errors are always JSON `{"error": "<readable message>"}` with a suitable status code: 400 bad input, 404 unknown/expired upload,
413 too large, 415 wrong type/corrupt image, 503 model could not be loaded, 500 unexpected.

Example:

```bash
curl -F "image=@photo.jpg" -F "styles=short,detailed" http://127.0.0.1:5000/api/caption
```

---

### 13.1 Social Media Caption Studio and optional LLM

BLIP remains the only image-understanding model. `backend/social.py` is a separate text layer that receives BLIP's
descriptions (never the pixels) and writes the four captions plus 10–15 hashtags taken from words in the description.

* **Template engine (default).** Wraps BLIP's wording in tone-specific openers and closers. It is **not** an LLM and
  the API (`engine: "template"`) and UI both say so. It adds no facts; people are never turned into identity hashtags and
  LinkedIn never gets emojis.
* **LLM engine (optional).** Configure on the *server*; keys never reach the browser:

```bash
export VISIONCAPTION_LLM_PROVIDER=anthropic      # or: openai (any OpenAI-compatible API)
export VISIONCAPTION_LLM_API_KEY=...             # secret
export VISIONCAPTION_LLM_MODEL=...               # optional (defaults: claude-haiku-5-5 / gpt-4o-mini)
export VISIONCAPTION_LLM_BASE_URL=...            # optional, for OpenAI-compatible servers
```
  If the LLM is unreachable or returns bad JSON the request still succeeds with templates and reports `llm_error`.

**Inference pipeline changes.** The vision encoder now runs once per image and is shared by all three styles; the
preprocessed tensor and encoder features are cached per upload (so "regenerate" only re-runs the decoder); GPU runs use
float16 (`VISIONCAPTION_FP16=0` to disable). If your transformers version does not support the encoder-reuse path the code
falls back to `model.generate()` automatically. Decoding settings are unchanged, so caption quality is unchanged. The
processing screen shows real server events and real elapsed times; there are no fake percentages or artificial delays.

---

## 14. Source-code walkthrough

### `backend/app.py` – the web API
Creates the Flask app and routes. `/api/upload` validates then stores a file; `/api/caption` finds it, calls the model, writes a history
entry and returns JSON. A `finally` block deletes temporary files created for a single request. History is a JSON file guarded by a
lock and written atomically. Central error handlers turn exceptions into JSON messages. On start-up it warms the model in a background thread.

### `backend/image_processing.py` – everything before the model
`validate_upload` enforces extension (jpg/jpeg/png), a 10 MB limit and that the **content** really is a JPEG/PNG (Pillow `verify`).
`load_rgb` fixes EXIF rotation, flattens transparency and enforces size limits (32–8000 px) to stop decompression-bomb images.
Uploads are stored under random UUID names (the user's file name is never used on disk), `find_temp` rejects path-traversal ids, and
`cleanup_expired` deletes anything older than 15 minutes. OpenCV computes brightness / sharpness (variance of Laplacian) and builds the
JPEG thumbnail used by the history page.

### `backend/model.py` – the AI
`CaptionModel` lazy-loads `BlipProcessor` + `BlipForConditionalGeneration`, picks CUDA when available, serialises generation with a lock and
reports friendly errors if weights cannot be loaded. `caption()` runs preprocessing once, then `generate()` for each style using
`STYLE_CONFIGS`; `variation=True` switches to sampling. `info()` exposes parameter counts and architecture sizes.

### `backend/dataset.py` – data preparation
Format readers for Flickr (token files and Kaggle CSV) and COCO (JSON), `make_splits` (image-level splits), `CaptionDataset`
(PyTorch Dataset returning tensors) and `make_collate_fn` (stacks a batch and masks padding). Has a CLI for inspection; it never downloads data.

### `backend/train.py` – fine-tuning
Loads the base model, builds data loaders, trains with AdamW + warm-up schedule, validates each epoch, and saves `last/` and `best/` checkpoints.

### `backend/evaluate.py` – scoring
Generates captions for the test split, computes BLEU-1..4 and METEOR, prints a comparison table and examples, and saves a JSON report.

### `frontend/src`
- `api.js` – all HTTP calls; converts failures into readable messages; client-side file validation.
- `context.jsx` – shared state (selected file, upload id, caption rounds, errors) so the Dashboard and Generate pages share one image; also copy and TXT-download helpers.
- `components/UploadCard.jsx` – drag-and-drop / browse, preview, file information, reset.
- `components/CaptionResults.jsx` – loading animation, caption cards, copy buttons, alternatives, download.
- `components/Sidebar.jsx` – navigation and live backend/model status.
- `pages/*` – the six pages. `styles.css` – the lavender/white theme, purple-blue gradients and responsive layout.

---

## 15. Testing

Backend: `cd backend && python -m pytest tests -q`. Browser: start the backend (optionally with the tiny model), `npm run build` in `frontend/`, then in `tests/e2e` run `npm install` and `node e2e.cjs fixtures` (set `CHROME_PATH` to use an existing Chrome/Chromium).


```bash
# backend (offline; uses a tiny random model, checks the code path – not caption quality)
cd backend && python -m pytest tests -q

# browser end-to-end (needs: npm run build in frontend/, and the backend running)
cd tests/e2e && npm install playwright && npx playwright install chromium
python make_fixtures.py fixtures
VISIONCAPTION_MODEL=../../checkpoints/tiny-test-model python ../../backend/app.py     # separate terminal
node e2e.cjs fixtures
```

(Create the tiny model first with `python backend/tests/make_tiny_model.py checkpoints/tiny-test-model`. Set `CHROME_PATH` to use an installed Chrome.)

---

## 16. Troubleshooting

| Symptom | Fix |
|---|---|
| “Cannot reach the server…” | Start the backend (`python app.py`); check port 5000 is free |
| “Could not load the model…” | First run needs internet access to huggingface.co; check proxy/firewall, or pre-download (6.2) |
| First caption takes very long | The ~1 GB model is downloading/loading. Later requests are much faster (the speed depends on your CPU/GPU; the UI shows the measured model time) |
| “File is too large” / “Unsupported file type” | Use a JPG/PNG under 10 MB |
| `ModuleNotFoundError` | Activate the virtual environment and run `pip install -r requirements.txt` |
| METEOR shows `n/a` | Install WordNet (6.4) |
| Port 5173 busy | Vite picks the next port automatically; use the URL it prints (add that origin to `VISIONCAPTION_CORS` only if you bypass the proxy) |

---

## 17. Viva questions and answers

- **Is the caption generated by a real model?** Yes – pretrained BLIP weights run in PyTorch on the uploaded pixels; there are no stored captions.
- **Did you train the model?** The web app uses pretrained weights (inference). `train.py` implements optional fine-tuning; report your own results only if you ran it.
- **What does the vision encoder do?** A ViT splits the image into patches and builds contextual feature vectors.
- **How does the decoder use the image?** Cross-attention from each text position to the patch features while generating tokens one by one.
- **Why different caption styles?** Same model, different decoding (beam count, length limits, repetition penalty); sampling gives alternatives.
- **Why split by image, not caption?** Otherwise the same image would appear in training and test, inflating scores.
- **Why BLEU and METEOR?** BLEU measures n-gram precision; METEOR adds stemming and synonyms. Both only approximate human judgement.
- **How is upload security handled?** Extension + real-content check, size and dimension limits, random server-side names, path-traversal protection, automatic cleanup, no keys or secrets in the code.

---

## 18. Future enhancements

- Fine-tune on COCO/Flickr30k and report before/after BLEU and METEOR.
- Larger models (BLIP-large, BLIP-2) and additional metrics (CIDEr, SPICE).
- Multilingual captions and text-to-speech for accessibility.
- User accounts and a database (SQLite/PostgreSQL) instead of the JSON history.
- Batch uploads, a production WSGI server (gunicorn/waitress) and Docker deployment.
- Visual question answering and attention heat-maps to explain what the model looked at.
