"""
train.py - OPTIONAL fine-tuning of BLIP on MS COCO / Flickr8k / Flickr30k
========================================================================
IMPORTANT - inference vs fine-tuning
------------------------------------
* The web app (app.py + model.py) only does PRETRAINED INFERENCE: it loads the weights published
  by Salesforce and never changes them.
* THIS script does FINE-TUNING: it continues training those weights on your chosen dataset so the
  model adapts to that dataset's vocabulary and style. Weights change; a new checkpoint is saved.

Typical use (after downloading a dataset yourself - see dataset.py --help-download):

    python train.py --dataset flickr8k --root /data/flickr8k --epochs 3 --batch-size 8
    python train.py --dataset flickr8k --root /data/flickr8k --max-images 500 --epochs 1   # quick trial

    # then serve the fine-tuned model in the web app:
    VISIONCAPTION_MODEL=../checkpoints/blip-flickr8k/best python app.py

Training the ~250M-parameter base model is slow on CPU. A GPU (even a free Colab T4) is strongly
recommended; use --freeze-vision to cut memory/time roughly in half.

Loss: BLIP's decoder is trained with next-token cross-entropy (language-modelling loss) on the
caption tokens given the image. Padding tokens are masked with -100 so they do not count.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import BlipForConditionalGeneration, BlipProcessor, get_linear_schedule_with_warmup

from dataset import CaptionDataset, load_records, make_collate_fn, make_splits, split_summary
from model import DEFAULT_MODEL_ID


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Fine-tune BLIP for image captioning.")
    ap.add_argument("--dataset", required=True, choices=("flickr8k", "flickr30k", "coco"))
    ap.add_argument("--root", required=True, help="extracted dataset folder")
    ap.add_argument("--base-model", default=os.environ.get("VISIONCAPTION_MODEL", DEFAULT_MODEL_ID),
                    help="Hub id or local folder to start from")
    ap.add_argument("--output-dir", default=None, help="default: ../checkpoints/blip-<dataset>")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1, help="accumulate gradients over N batches")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--max-length", type=int, default=40, help="max caption tokens")
    ap.add_argument("--max-images", type=int, default=None, help="use a random subset of images")
    ap.add_argument("--freeze-vision", action="store_true", help="train only the text decoder")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args(argv)


@torch.no_grad()
def validate(model, loader, device, amp: bool) -> float:
    """Validation pipeline: mean loss over the validation split (no gradient updates)."""
    model.eval()
    total, n = 0.0, 0
    for batch in tqdm(loader, desc="validate", leave=False):
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            loss = model(**batch).loss
        total += loss.item() * batch["input_ids"].size(0)
        n += batch["input_ids"].size(0)
    return total / max(n, 1)


def main(argv=None) -> dict:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    amp = device.type == "cuda"
    out_dir = Path(args.output_dir or Path(__file__).resolve().parent.parent / "checkpoints" / f"blip-{args.dataset}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading base model: {args.base_model}  (device: {device})")
    processor = BlipProcessor.from_pretrained(args.base_model)
    model = BlipForConditionalGeneration.from_pretrained(args.base_model).to(device)
    if args.freeze_vision:
        for p in model.vision_model.parameters():
            p.requires_grad = False
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {trainable / 1e6:.1f} M")

    records, official = load_records(args.dataset, args.root, args.max_images)
    splits = make_splits(records, official, seed=args.seed)
    print(split_summary(splits))
    if not splits["train"] or not splits["val"]:
        raise SystemExit("Train/validation split is empty - use more images (or remove --max-images).")
    (out_dir / "splits.json").write_text(json.dumps(
        {k: [r["image"] for r in v] for k, v in splits.items()}), encoding="utf-8")

    collate = make_collate_fn(processor.tokenizer.pad_token_id)
    mk = lambda recs, train: DataLoader(  # noqa: E731
        CaptionDataset(recs, processor, train=train, max_length=args.max_length),
        batch_size=args.batch_size, shuffle=train, num_workers=args.workers, collate_fn=collate)
    train_loader, val_loader = mk(splits["train"], True), mk(splits["val"], False)

    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                              lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, math.ceil(len(train_loader) / args.grad_accum) * args.epochs)
    sched = get_linear_schedule_with_warmup(optim, int(total_steps * args.warmup_ratio), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    history, best_val = [], float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, seen, t0 = 0.0, 0, time.time()
        optim.zero_grad(set_to_none=True)
        bar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}")
        for step, batch in enumerate(bar, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                loss = model(**batch).loss                               # LM cross-entropy
            scaler.scale(loss / args.grad_accum).backward()
            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optim)
                scaler.update()
                sched.step()
                optim.zero_grad(set_to_none=True)
            running += loss.item() * batch["input_ids"].size(0)
            seen += batch["input_ids"].size(0)
            bar.set_postfix(loss=f"{running / seen:.4f}")

        train_loss = running / max(seen, 1)
        val_loss = validate(model, val_loader, device, amp)
        row = {"epoch": epoch, "train_loss": round(train_loss, 5), "val_loss": round(val_loss, 5),
               "seconds": round(time.time() - t0, 1)}
        history.append(row)
        print(row)

        model.save_pretrained(out_dir / "last")                          # checkpoint every epoch
        processor.save_pretrained(out_dir / "last")
        if val_loss < best_val:                                          # keep the best by val loss
            best_val = val_loss
            model.save_pretrained(out_dir / "best")
            processor.save_pretrained(out_dir / "best")
            print(f"  new best checkpoint saved -> {out_dir / 'best'}")

    (out_dir / "training_history.json").write_text(json.dumps(
        {"args": vars(args), "history": history, "best_val_loss": best_val}, indent=2), encoding="utf-8")
    print(f"\nDone. Best validation loss {best_val:.4f}. Checkpoints in {out_dir}")
    print(f"Evaluate:  python evaluate.py --dataset {args.dataset} --root {args.root} "
          f"--model {out_dir / 'best'} --splits {out_dir / 'splits.json'}")
    return {"best_val_loss": best_val, "history": history, "output_dir": str(out_dir)}


if __name__ == "__main__":
    main()
