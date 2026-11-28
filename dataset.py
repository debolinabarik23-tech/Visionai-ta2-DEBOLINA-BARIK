"""
dataset.py - dataset preparation for MS COCO, Flickr8k and Flickr30k
====================================================================
This module NEVER downloads anything. You download a dataset yourself (links in the README /
`python dataset.py --help-download`) and point `--root` at the extracted folder.

What it does
------------
1. load_records()      read image-caption pairs  -> list of {"image": path, "captions": [..]}
2. make_splits()       train / validation / test split (official split when one exists)
3. CaptionDataset      PyTorch Dataset: opens + preprocesses the image and tokenizes the caption
4. make_collate_fn()   batches variable-length captions (padding labels become -100 so the loss
                       ignores them)

Expected folder layouts
-----------------------
Flickr8k   root/Images/*.jpg  and  root/captions.txt  (Kaggle CSV: image,caption)
           or  root/Flickr8k.token.txt  (image.jpg#0<TAB>caption)  [+ Flickr_8k.{train,dev,test}Images.txt]
Flickr30k  root/Images/*.jpg (or flickr30k_images/)  and  root/captions.txt (Kaggle CSV)
           or  root/results_20130124.token  or  root/results.csv  (image_name| comment_number| comment)
COCO       root/annotations/captions_train2017.json (+ captions_val2017.json)
           root/train2017/*.jpg, root/val2017/*.jpg   (2014 naming also detected)

Quick check:  python dataset.py --dataset flickr8k --root /data/flickr8k --inspect
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset

from image_processing import load_rgb

Record = Dict[str, object]          # {"image": str, "captions": List[str]}
DATASETS = ("flickr8k", "flickr30k", "coco")

DOWNLOAD_HELP = """\
Download the dataset yourself (nothing is downloaded automatically):
  Flickr8k  (~1 GB)   https://www.kaggle.com/datasets/adityajn105/flickr8k
  Flickr30k (~4.4 GB) https://www.kaggle.com/datasets/adityajn105/flickr30k
  MS COCO   (~19 GB)  https://cocodataset.org/#download  (2017 train images, val images, annotations)
Extract it, then pass the folder with --root.  Start with Flickr8k: it is small and fast.
"""


# --------------------------------------------------------------------------- #
# Reading captions
# --------------------------------------------------------------------------- #
def _find_images_dir(root: Path, candidates: Tuple[str, ...]) -> Path:
    for name in candidates:
        if (root / name).is_dir():
            return root / name
    return root                                    # images directly in root


def _clean(caption: str) -> str:
    return " ".join(caption.strip().split())


def _group(pairs, images_dir: Path) -> List[Record]:
    grouped: Dict[str, List[str]] = defaultdict(list)
    for img, cap in pairs:
        cap = _clean(cap)
        if cap:
            grouped[img.strip()].append(cap)
    records = []
    for img, caps in grouped.items():
        path = images_dir / img
        if path.is_file():
            records.append({"image": str(path), "captions": caps})
    return sorted(records, key=lambda r: r["image"])


def _read_token_file(path: Path, sep: str = "\t") -> List[Tuple[str, str]]:
    pairs = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if sep in line:
            left, cap = line.split(sep, 1)
            pairs.append((left.split("#")[0], cap))
    return pairs


def _read_kaggle_csv(path: Path) -> List[Tuple[str, str]]:
    with path.open(encoding="utf-8", errors="replace", newline="") as f:
        head = f.readline()
        f.seek(0)
        delim = "|" if "|" in head else ","
        reader = csv.reader(f, delimiter=delim, skipinitialspace=True)
        rows = list(reader)
    if rows and rows[0] and rows[0][0].strip().lower() in ("image", "image_name", "filename"):
        rows = rows[1:]
    pairs = []
    for row in rows:
        if len(row) >= 3 and delim == "|":          # image_name| comment_number| comment
            pairs.append((row[0], row[2]))
        elif len(row) >= 2:                          # image,caption
            pairs.append((row[0], ",".join(row[1:])))
    return pairs


def _load_flickr(root: Path) -> Tuple[List[Record], Dict[str, List[str]]]:
    images_dir = _find_images_dir(root, ("Images", "images", "Flicker8k_Dataset", "Flickr8k_Dataset",
                                         "flickr30k_images", "Flickr30k_Images", "Flicker30k_Dataset"))
    pairs = None
    for name in ("captions.txt", "captions.csv", "results.csv"):
        if (root / name).is_file():
            pairs = _read_kaggle_csv(root / name)
            break
    if pairs is None:
        for name in ("Flickr8k.token.txt", "Flickr8k.lemma.token.txt", "results_20130124.token", "results.token"):
            if (root / name).is_file():
                pairs = _read_token_file(root / name)
                break
    if pairs is None:
        raise FileNotFoundError(f"No Flickr caption file found in {root}. Expected captions.txt, "
                                "Flickr8k.token.txt, results.csv or results_20130124.token.")
    records = _group(pairs, images_dir)
    if not records:
        raise FileNotFoundError(f"Captions were read but no matching images were found in {images_dir}.")
    # Official Flickr8k split lists
    official: Dict[str, List[str]] = {}
    for split, fname in (("train", "Flickr_8k.trainImages.txt"), ("val", "Flickr_8k.devImages.txt"),
                         ("test", "Flickr_8k.testImages.txt")):
        f = root / fname
        if f.is_file():
            official[split] = [l.strip() for l in f.read_text().splitlines() if l.strip()]
    return records, official


def _load_coco(root: Path) -> Tuple[List[Record], Dict[str, List[str]]]:
    ann_dir = root / "annotations"
    if not ann_dir.is_dir():
        raise FileNotFoundError(f"{ann_dir} not found. Expected the COCO 'annotations' folder.")
    records: List[Record] = []
    official: Dict[str, List[str]] = {"train": [], "val_pool": []}
    for split, year_files in (("train", ("captions_train2017.json", "captions_train2014.json")),
                              ("val_pool", ("captions_val2017.json", "captions_val2014.json"))):
        ann_file = next((ann_dir / f for f in year_files if (ann_dir / f).is_file()), None)
        if ann_file is None:
            continue
        data = json.loads(ann_file.read_text(encoding="utf-8"))
        id_to_file = {im["id"]: im["file_name"] for im in data["images"]}
        by_img: Dict[int, List[str]] = defaultdict(list)
        for a in data["annotations"]:
            by_img[a["image_id"]].append(_clean(a["caption"]))
        folder_name = ann_file.stem.replace("captions_", "")              # train2017
        images_dir = next((p for p in (root / folder_name, root / "images" / folder_name, root / "images")
                           if p.is_dir()), root)
        for iid, caps in by_img.items():
            path = images_dir / id_to_file[iid]
            if path.is_file():
                records.append({"image": str(path), "captions": caps})
                official[split].append(path.name)
    if not records:
        raise FileNotFoundError("COCO annotations were found but no matching images were found. "
                                "Check that train2017/ (and val2017/) are inside --root.")
    return sorted(records, key=lambda r: r["image"]), official


def load_records(dataset: str, root: str, max_images: Optional[int] = None) -> Tuple[List[Record], dict]:
    """Return (records, official_split_info). Raises FileNotFoundError with a clear message."""
    dataset = dataset.lower()
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose from {DATASETS}.")
    root_p = Path(root).expanduser()
    if not root_p.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {root_p}\n{DOWNLOAD_HELP}")
    records, official = _load_coco(root_p) if dataset == "coco" else _load_flickr(root_p)
    if max_images:
        rng = random.Random(0)
        records = rng.sample(records, min(max_images, len(records)))
        records.sort(key=lambda r: r["image"])
    return records, official


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #
def make_splits(records: List[Record], official: Optional[dict] = None,
                ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1), seed: int = 42) -> Dict[str, List[Record]]:
    """Official split if available (Flickr8k files; COCO train/val), else a seeded random split.

    The split is by IMAGE (never by caption) so the same picture never appears in both train and test.
    """
    official = official or {}
    by_name = {Path(r["image"]).name: r for r in records}

    if all(k in official for k in ("train", "val", "test")):                   # Flickr8k official
        return {k: [by_name[n] for n in official[k] if n in by_name] for k in ("train", "val", "test")}

    if official.get("train") and official.get("val_pool"):                    # COCO: val -> val + test
        rng = random.Random(seed)
        pool = [by_name[n] for n in official["val_pool"] if n in by_name]
        rng.shuffle(pool)
        half = len(pool) // 2
        return {"train": [by_name[n] for n in official["train"] if n in by_name],
                "val": pool[:half], "test": pool[half:]}

    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("ratios must sum to 1.0")
    rng = random.Random(seed)
    shuffled = records[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train, n_val = int(n * ratios[0]), int(n * ratios[1])
    return {"train": shuffled[:n_train], "val": shuffled[n_train:n_train + n_val],
            "test": shuffled[n_train + n_val:]}


# --------------------------------------------------------------------------- #
# PyTorch Dataset
# --------------------------------------------------------------------------- #
class CaptionDataset(Dataset):
    """Yields model-ready tensors for BlipForConditionalGeneration.

    * image   -> opened with Pillow, EXIF-fixed, RGB, then resized/normalised by the BLIP processor
    * caption -> tokenized by the BLIP (BERT) tokenizer; one of the image's captions is chosen at
                 random in training (data augmentation) and the first one otherwise (repeatable).
    """

    def __init__(self, records: List[Record], processor, train: bool, max_length: int = 40):
        self.records, self.processor, self.train, self.max_length = records, processor, train, max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        image = load_rgb(rec["image"])
        caption = random.choice(rec["captions"]) if self.train else rec["captions"][0]
        enc = self.processor(images=image, text=caption, padding="max_length", truncation=True,
                             max_length=self.max_length, return_tensors="pt")
        item = {k: v.squeeze(0) for k, v in enc.items()}
        return item


def make_collate_fn(pad_token_id: int):
    def collate(batch: List[dict]) -> dict:
        out = {k: torch.stack([b[k] for b in batch]) for k in batch[0]}
        labels = out["input_ids"].clone()
        labels[labels == pad_token_id] = -100              # loss ignores padding
        out["labels"] = labels
        return out
    return collate


def split_summary(splits: Dict[str, List[Record]]) -> str:
    lines = []
    for name, recs in splits.items():
        caps = sum(len(r["captions"]) for r in recs)
        lines.append(f"{name:>5}: {len(recs):>7} images, {caps:>8} captions")
    return "\n".join(lines)


def save_splits(splits: Dict[str, List[Record]], path: str) -> None:
    Path(path).write_text(json.dumps(splits, indent=1), encoding="utf-8")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect / split an image-caption dataset (no downloads).")
    ap.add_argument("--dataset", choices=DATASETS)
    ap.add_argument("--root", help="folder where you extracted the dataset")
    ap.add_argument("--max-images", type=int, help="use only a random subset (quick experiments)")
    ap.add_argument("--inspect", action="store_true", help="print statistics and sample pairs")
    ap.add_argument("--save-splits", metavar="FILE", help="write the splits to a JSON file")
    ap.add_argument("--help-download", action="store_true", help="show where to download the datasets")
    a = ap.parse_args()
    if a.help_download or not (a.dataset and a.root):
        print(DOWNLOAD_HELP)
        return
    records, official = load_records(a.dataset, a.root, a.max_images)
    splits = make_splits(records, official)
    print(f"{a.dataset}: {len(records)} images with captions\n" + split_summary(splits))
    if a.inspect:
        for r in records[:3]:
            print("\n", r["image"])
            for c in r["captions"][:5]:
                print("   -", c)
    if a.save_splits:
        save_splits(splits, a.save_splits)
        print("splits saved to", a.save_splits)


if __name__ == "__main__":
    main()
