"""
model.py
========
Wraps the Hugging Face BLIP image-captioning model.

Pipeline implemented here
-------------------------
Image Input -> Image Preprocessing -> Vision Encoder -> Feature Extraction
            -> Language Decoder -> Generated Caption

1. Image Preprocessing : ``BlipProcessor`` resizes to 384x384, rescales and normalises
                         the pixels, producing ``pixel_values`` (a float tensor).
2. Vision Encoder      : a Vision Transformer (ViT) splits the image into 16x16 patches
                         and runs self-attention over them.
3. Feature Extraction  : the ViT output is a sequence of patch embeddings
                         (``image_embeds``) - the visual features.
4. Language Decoder    : a BERT-style text decoder generates the caption token by token,
                         using cross-attention to look at ``image_embeds``.
5. Caption             : tokens are decoded back to text by the tokenizer.

This is PRETRAINED INFERENCE: no weights are changed here. Fine-tuning lives in train.py.

Which weights are loaded?  By default ``Salesforce/blip-image-captioning-base``. Set the
environment variable ``VISIONCAPTION_MODEL`` to another Hub id, or to a local folder
(for example a checkpoint produced by train.py), to change that.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import OrderedDict
from typing import Dict, Iterator, List, Optional

import torch
from PIL import Image

from image_processing import preprocess_for_model

DEFAULT_MODEL_ID = "Salesforce/blip-image-captioning-base"
FEATURE_CACHE_SIZE = 8      # preprocessed tensors + encoder features kept for regeneration
log = logging.getLogger("visioncaption.model")

# Caption "styles" are different decoding strategies of the SAME model (no extra models).
#   short       - few tokens, greedy-ish beam search  -> terse caption
#   descriptive - beam search, normal length          -> the standard BLIP caption
#   detailed    - forced minimum length, longer beams, repetition penalty
STYLE_CONFIGS: Dict[str, dict] = {
    "short": dict(max_new_tokens=14, min_new_tokens=3, num_beams=3, repetition_penalty=1.0),
    "descriptive": dict(max_new_tokens=40, min_new_tokens=8, num_beams=5, repetition_penalty=1.1),
    "detailed": dict(max_new_tokens=75, min_new_tokens=28, num_beams=5, repetition_penalty=1.4,
                     length_penalty=1.5, no_repeat_ngram_size=3),
}
# "Alternative" captions use nucleus sampling so each regeneration can differ.
VARIATION_OVERRIDES = dict(do_sample=True, top_p=0.9, temperature=0.9, num_beams=1)


class ModelLoadError(RuntimeError):
    pass


class CaptionModel:
    """Lazy-loading, thread-safe BLIP captioner."""

    def __init__(self, model_id: Optional[str] = None, device: Optional[str] = None):
        self.model_id = model_id or os.environ.get("VISIONCAPTION_MODEL", DEFAULT_MODEL_ID)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._processor = None
        self._lock = threading.Lock()          # one generation at a time; protects lazy load
        self.load_seconds: Optional[float] = None
        self.last_error: Optional[str] = None
        self._features: "OrderedDict[str, tuple]" = OrderedDict()   # cache_key -> (pixel_values, image_embeds)
        self._fast_decode = True                # encoder-once path; falls back to model.generate() if unsupported
        self.use_half = False

    # ------------------------------------------------------------------ loading
    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load weights once. Raises ModelLoadError with a human-readable reason."""
        if self.loaded:
            return
        with self._lock:
            if self.loaded:
                return
            from transformers import BlipForConditionalGeneration, BlipProcessor
            start = time.time()
            try:
                self._processor = BlipProcessor.from_pretrained(self.model_id)
                self._model = BlipForConditionalGeneration.from_pretrained(self.model_id)
                self._model.to(self.device).eval()
                if self.device == "cuda" and os.environ.get("VISIONCAPTION_FP16", "1") == "1":
                    self._model.half()                     # ~2x faster on GPU, same captions in practice
                    self.use_half = True
            except Exception as exc:                       # network, disk, bad id, ...
                self._model = self._processor = None
                self.last_error = f"{type(exc).__name__}: {exc}"
                raise ModelLoadError(
                    f"Could not load the model '{self.model_id}'. If this is the first run, an "
                    "internet connection to huggingface.co is needed to download the weights "
                    "(about 1 GB, cached afterwards). Details: " + str(exc)[:300]) from exc
            self.last_error = None
            self.load_seconds = round(time.time() - start, 2)

    # ---------------------------------------------------------------- inference
    def _decoder_cfg(self, style: str, variation: bool) -> dict:
        cfg = dict(STYLE_CONFIGS[style])
        if variation:
            cfg.update(VARIATION_OVERRIDES)
            cfg.pop("length_penalty", None)    # not meaningful for sampling
        return cfg

    @staticmethod
    def _finish(text: str) -> str:
        text = text.strip()
        return text[:1].upper() + text[1:] if text else text

    @torch.inference_mode()
    def _encode(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Vision encoder (ViT) -> patch embeddings. Run ONCE per image and reused for every style."""
        return self._model.vision_model(pixel_values=pixel_values)[0]

    @torch.inference_mode()
    def _decode(self, pixel_values: torch.Tensor, image_embeds: torch.Tensor, style: str, variation: bool) -> str:
        cfg = self._decoder_cfg(style, variation)
        if self._fast_decode:
            try:
                c = self._model.config.text_config
                ids_in = torch.full((image_embeds.size(0), 1), c.bos_token_id, dtype=torch.long, device=image_embeds.device)
                mask = torch.ones(image_embeds.shape[:-1], dtype=torch.long, device=image_embeds.device)
                ids = self._model.text_decoder.generate(
                    input_ids=ids_in, eos_token_id=c.sep_token_id, pad_token_id=c.pad_token_id,
                    encoder_hidden_states=image_embeds, encoder_attention_mask=mask, **cfg)
                return self._finish(self._processor.batch_decode(ids, skip_special_tokens=True)[0])
            except Exception as exc:                       # different transformers version: use the stock API
                self._fast_decode = False
                log.warning("Encoder-reuse decoding unavailable (%s); using model.generate().", exc)
        ids = self._model.generate(pixel_values=pixel_values, **cfg)
        return self._finish(self._processor.batch_decode(ids, skip_special_tokens=True)[0])

    def _remember(self, key: Optional[str], pixel_values, image_embeds) -> None:
        if not key:
            return
        self._features[key] = (pixel_values, image_embeds)
        self._features.move_to_end(key)
        while len(self._features) > FEATURE_CACHE_SIZE:
            self._features.popitem(last=False)

    def forget(self, key: str) -> None:
        with self._lock:
            self._features.pop(key, None)

    def pipeline(self, image: Image.Image, styles: List[str], variation: bool = False,
                 seed: Optional[int] = None, cache_key: Optional[str] = None) -> Iterator[dict]:
        """Run the real pipeline and yield what is *actually happening*, in order:

            {"event": "stage", "stage": "preprocess" | "encode" | "decode", "style": ...}
            {"event": "caption", "style", "text", "seconds"}
            {"event": "done", "result": {...}}

        ``cache_key`` (the upload id) lets "regenerate" reuse the preprocessed tensor and the
        encoder features, so only the language decoder runs again.
        """
        bad = [s for s in styles if s not in STYLE_CONFIGS]
        if bad:
            raise ValueError(f"Unknown caption style(s): {', '.join(bad)}")
        self.load()
        with self._lock:
            t_total = time.time()
            if seed is not None:
                torch.manual_seed(seed)
            cached = self._features.get(cache_key) if cache_key else None
            if cached is not None:
                pixel_values, image_embeds = cached
                self._features.move_to_end(cache_key)
                t_pre = t_enc = 0.0
                yield {"event": "stage", "stage": "preprocess", "cached": True}
                yield {"event": "stage", "stage": "encode", "cached": True}
            else:
                yield {"event": "stage", "stage": "preprocess", "cached": False}
                t0 = time.time()
                prepared = preprocess_for_model(image)
                pixel_values = self._processor(images=prepared, return_tensors="pt")["pixel_values"].to(self.device)
                if self.use_half:
                    pixel_values = pixel_values.half()
                t_pre = time.time() - t0
                yield {"event": "stage", "stage": "encode", "cached": False}
                t1 = time.time()
                image_embeds = self._encode(pixel_values)
                t_enc = time.time() - t1
                self._remember(cache_key, pixel_values, image_embeds)
            captions = []
            for style in styles:
                yield {"event": "stage", "stage": "decode", "style": style}
                t2 = time.time()
                text = self._decode(pixel_values, image_embeds, style, variation)
                item = {"style": style, "text": text, "seconds": round(time.time() - t2, 3)}
                captions.append(item)
                yield {"event": "caption", **item}
            yield {"event": "done", "result": {
                "captions": captions,
                "preprocess_seconds": round(t_pre, 3),
                "encode_seconds": round(t_enc, 3),
                "features_cached": cached is not None,
                "total_seconds": round(time.time() - t_total, 3),
                "variation": variation,
                "model_id": self.model_id,
                "device": self.device,
            }}

    def caption(self, image: Image.Image, styles: List[str], variation: bool = False,
                seed: Optional[int] = None, cache_key: Optional[str] = None) -> dict:
        """Run the full pipeline and return captions + timing for every requested style."""
        result = None
        for ev in self.pipeline(image, styles, variation=variation, seed=seed, cache_key=cache_key):
            if ev["event"] == "done":
                result = ev["result"]
        return result

    # --------------------------------------------------------------------- info
    def info(self) -> dict:
        params = None
        cfg = {}
        if self.loaded:
            params = sum(p.numel() for p in self._model.parameters())
            c = self._model.config
            cfg = {
                "vision_hidden_size": c.vision_config.hidden_size,
                "vision_layers": c.vision_config.num_hidden_layers,
                "vision_heads": c.vision_config.num_attention_heads,
                "image_size": c.vision_config.image_size,
                "patch_size": c.vision_config.patch_size,
                "text_hidden_size": c.text_config.hidden_size,
                "text_layers": c.text_config.num_hidden_layers,
                "vocab_size": c.text_config.vocab_size,
            }
        return {
            "name": "BLIP (Bootstrapping Language-Image Pre-training)",
            "model_id": self.model_id,
            "mode": "Pretrained inference (no fine-tuning performed by the web app)",
            "device": self.device,
            "loaded": self.loaded,
            "load_seconds": self.load_seconds,
            "last_error": self.last_error,
            "parameters": params,
            "parameters_readable": f"{params / 1e6:.1f} M" if params else None,
            "config": cfg,
            "styles": {k: v for k, v in STYLE_CONFIGS.items()},
            "half_precision": self.use_half,
            "feature_cache_entries": len(self._features),
            "framework": {"torch": torch.__version__, "cuda_available": torch.cuda.is_available()},
        }
