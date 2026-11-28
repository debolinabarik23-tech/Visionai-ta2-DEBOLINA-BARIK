"""
evaluate.py - BLEU / METEOR evaluation of caption models
========================================================
Generates a caption for every image of the TEST split and scores it against the human reference
captions (each image has ~5 references).

Metrics
-------
BLEU-1..4  n-gram precision between the generated caption and the references (nltk corpus_bleu,
           smoothed). Higher is better; COCO-style BLEU-4 of 0.3-0.4 is typical for good models.
METEOR     unigram matching with stemming and WordNet synonyms (nltk). Needs the WordNet corpus:
           python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
           If it is not installed, METEOR is skipped with a message and BLEU is still reported.

Compare pretrained vs fine-tuned on the SAME images:

    python evaluate.py --dataset flickr8k --root /data/flickr8k --max-samples 500 \
        --model Salesforce/blip-image-captioning-base ../checkpoints/blip-flickr8k/best

Add --splits ../checkpoints/blip-flickr8k/splits.json to reuse the exact split used in training.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
from tqdm import tqdm
from transformers import BlipForConditionalGeneration, BlipProcessor

from dataset import load_records, make_splits
from image_processing import load_rgb
from model import DEFAULT_MODEL_ID


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def bleu_scores(hypotheses: List[List[str]], references: List[List[List[str]]]) -> Dict[str, float]:
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
    smooth = SmoothingFunction().method1
    weights = {"BLEU-1": (1, 0, 0, 0), "BLEU-2": (.5, .5, 0, 0),
               "BLEU-3": (1 / 3, 1 / 3, 1 / 3, 0), "BLEU-4": (.25, .25, .25, .25)}
    return {name: round(corpus_bleu(references, hypotheses, weights=w, smoothing_function=smooth), 4)
            for name, w in weights.items()}


def meteor_score_mean(hypotheses: List[List[str]], references: List[List[List[str]]]) -> Optional[float]:
    from nltk.translate.meteor_score import meteor_score

    def compute() -> float:
        scores = [meteor_score(refs, hyp) for hyp, refs in zip(hypotheses, references)]
        return round(sum(scores) / len(scores), 4)

    try:
        return compute()
    except LookupError:                       # WordNet corpus missing: try to fetch it once
        import nltk
        for pkg in ("wordnet", "omw-1.4"):
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass
    try:
        return compute()
    except LookupError:
        print("  [METEOR skipped] WordNet is not installed and could not be downloaded. Run: "
              "python -c \"import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')\"")
        return None


@torch.no_grad()
def generate_captions(model_id: str, records: List[dict], device: str, batch_size: int,
                      num_beams: int, max_new_tokens: int) -> Dict[str, object]:
    processor = BlipProcessor.from_pretrained(model_id)
    model = BlipForConditionalGeneration.from_pretrained(model_id).to(device).eval()
    outputs, t0 = [], time.time()
    for i in tqdm(range(0, len(records), batch_size), desc=Path(str(model_id)).name):
        batch = records[i:i + batch_size]
        images = [load_rgb(r["image"]) for r in batch]
        pix = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
        ids = model.generate(pixel_values=pix, num_beams=num_beams, max_new_tokens=max_new_tokens)
        outputs += [t.strip() for t in processor.batch_decode(ids, skip_special_tokens=True)]
    return {"captions": outputs, "seconds": round(time.time() - t0, 1)}


def evaluate_model(model_id: str, records: List[dict], device: str, batch_size: int,
                   num_beams: int, max_new_tokens: int) -> dict:
    gen = generate_captions(model_id, records, device, batch_size, num_beams, max_new_tokens)
    hyps = [tokenize(c) for c in gen["captions"]]
    refs = [[tokenize(c) for c in r["captions"]] for r in records]
    metrics = bleu_scores(hyps, refs)
    metrics["METEOR"] = meteor_score_mean(hyps, refs)
    comparisons = [{"image": r["image"], "generated": g, "references": r["captions"]}
                   for r, g in zip(records, gen["captions"])]
    return {"model": str(model_id), "n_images": len(records), "metrics": metrics,
            "generation_seconds": gen["seconds"], "comparisons": comparisons}


def main(argv=None) -> List[dict]:
    ap = argparse.ArgumentParser(description="Evaluate BLIP caption models with BLEU and METEOR.")
    ap.add_argument("--dataset", required=True, choices=("flickr8k", "flickr30k", "coco"))
    ap.add_argument("--root", required=True)
    ap.add_argument("--model", nargs="+", default=[DEFAULT_MODEL_ID],
                    help="one or more Hub ids / checkpoint folders (compared on the same images)")
    ap.add_argument("--splits", help="splits.json written by train.py (uses its test split)")
    ap.add_argument("--max-samples", type=int, default=200, help="evaluate on at most N test images")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-beams", type=int, default=5)
    ap.add_argument("--max-new-tokens", type=int, default=30)
    ap.add_argument("--output", default="evaluation_report.json")
    ap.add_argument("--show", type=int, default=5, help="print N generated-vs-reference examples")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)

    records, official = load_records(a.dataset, a.root)
    by_path = {r["image"]: r for r in records}
    if a.splits:
        saved = json.loads(Path(a.splits).read_text(encoding="utf-8"))
        test = [by_path[p] for p in saved["test"] if p in by_path]
    else:
        test = make_splits(records, official)["test"]
    test = test[:a.max_samples]
    if not test:
        raise SystemExit("The test split is empty.")
    print(f"Evaluating on {len(test)} test images from {a.dataset}")

    reports = [evaluate_model(m, test, a.device, a.batch_size, a.num_beams, a.max_new_tokens) for m in a.model]

    print("\n" + "=" * 72)
    print(f"{'model':<42}{'BLEU-1':>7}{'BLEU-4':>8}{'METEOR':>8}")
    for r in reports:
        m = r["metrics"]
        meteor = "n/a" if m["METEOR"] is None else f"{m['METEOR']:.4f}"
        print(f"{Path(r['model']).as_posix()[-41:]:<42}{m['BLEU-1']:>7.4f}{m['BLEU-4']:>8.4f}{meteor:>8}")
    print("=" * 72)
    for i in range(min(a.show, len(test))):
        print(f"\n[{Path(test[i]['image']).name}]")
        for r in reports:
            print(f"  {Path(r['model']).name[:18]:<18} -> {r['comparisons'][i]['generated']}")
        for ref in test[i]["captions"][:3]:
            print(f"  {'reference':<18} -> {ref}")

    Path(a.output).write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nFull report (all generated-vs-reference pairs) saved to {a.output}")
    return reports


if __name__ == "__main__":
    main()
