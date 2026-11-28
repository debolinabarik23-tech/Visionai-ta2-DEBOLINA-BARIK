"""
make_tiny_model.py - OFFLINE SMOKE-TEST FIXTURE (not a real captioner!)
=======================================================================
Builds a very small, RANDOMLY INITIALISED BLIP model plus a toy tokenizer and saves them to a
folder. It lets you test the whole code path (API, preprocessing, ViT encoder, text decoder,
generate(), training loop, evaluation) without downloading ~1 GB of weights.

Captions from this model are meaningless word salad. Use the real pretrained model
(Salesforce/blip-image-captioning-base) for real captions.

    python tests/make_tiny_model.py ../checkpoints/tiny-test-model
    VISIONCAPTION_MODEL=../checkpoints/tiny-test-model python app.py
"""
import sys
import tempfile
from pathlib import Path

import torch
from transformers import (BertTokenizerFast, BlipConfig, BlipForConditionalGeneration,
                          BlipImageProcessor, BlipProcessor)

WORDS = ("a an the of on in with and at is are man woman boy girl child dog cat bird horse car bus "
         "bike tree grass beach sea water sky mountain street road building house person people "
         "standing sitting running walking playing holding riding looking young old big small "
         "red blue green white black brown yellow field park city table food picture photo of").split()


def build(out_dir: str) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(set(WORDS))
    try:                                   # transformers >= 5 takes a vocab dict
        tokenizer = BertTokenizerFast(vocab={w: i for i, w in enumerate(vocab)}, do_lower_case=True)
    except TypeError:                      # older versions need a vocab file
        vocab_file = Path(tempfile.mkdtemp()) / "vocab.txt"
        vocab_file.write_text("\n".join(vocab) + "\n", encoding="utf-8")
        tokenizer = BertTokenizerFast(vocab_file=str(vocab_file), do_lower_case=True)
    assert len(tokenizer) == len(vocab), "toy tokenizer failed to load its vocabulary"

    image_processor = BlipImageProcessor(size={"height": 64, "width": 64})
    processor = BlipProcessor(image_processor=image_processor, tokenizer=tokenizer)

    cfg = BlipConfig(
        vision_config=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                           num_attention_heads=4, image_size=64, patch_size=16),
        text_config=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, vocab_size=len(vocab), encoder_hidden_size=64,
                         bos_token_id=tokenizer.cls_token_id, sep_token_id=tokenizer.sep_token_id,
                         pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.sep_token_id,
                         max_position_embeddings=128),
    )
    cfg.text_config.bos_token_id = tokenizer.cls_token_id
    cfg.text_config.sep_token_id = tokenizer.sep_token_id
    cfg.text_config.pad_token_id = tokenizer.pad_token_id
    cfg.text_config.eos_token_id = tokenizer.sep_token_id
    torch.manual_seed(0)
    model = BlipForConditionalGeneration(cfg)
    model.save_pretrained(out)
    processor.save_pretrained(out)
    return out


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "../checkpoints/tiny-test-model"
    print("Saved tiny random test model to", build(target).resolve())
