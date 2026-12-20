"""Load the public base encoder once. Trained checkpoints are fully local."""
import json
import os
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import AutoModelForQuestionAnswering

from .spans import MARKERS

BASE = "ai-forever/ruRoberta-large"
REVISION = "5192d064ca6ac67c14c40e017ce41612e010f05f"
CACHE = Path("research/.cache")
SNAPSHOT = CACHE / "models--ai-forever--ruRoberta-large" / "snapshots" / REVISION


def fetch():
    from huggingface_hub import hf_hub_download
    for filename in ("vocab.json", "merges.txt", "config.json", "pytorch_model.bin"):
        hf_hub_download(BASE, filename, revision=REVISION, cache_dir=CACHE, token=False)


def tokenizer_at(path=SNAPSHOT):
    tok = Tokenizer(models.BPE.from_file(str(path / "vocab.json"), str(path / "merges.txt")))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.post_processor = processors.ByteLevel(trim_offsets=True)
    if [tok.token_to_id(t) for t in ("<pad>", "<s>", "</s>")] != [0, 1, 2]:
        raise ValueError("Unexpected token IDs")
    return tok


def initialize(tokenizer, path=SNAPSHOT, *, verifier=False):
    # The published config aliases padding to BOS, while the actual vocabulary uses 0.
    cls = AutoModelForQuestionAnswering
    labels = MARKERS
    if verifier:
        from transformers import AutoModelForSequenceClassification
        cls = AutoModelForSequenceClassification
        labels = MARKERS + ("[", "]")
    model = cls.from_pretrained(
        path, local_files_only=True, weights_only=True, pad_token_id=0,
    )
    first = tokenizer.get_vocab_size(with_added_tokens=False)
    if model.config.vocab_size < first + len(labels):
        model.resize_token_embeddings(first + len(labels), mean_resizing=False)
    with torch.no_grad():
        weights = model.get_input_embeddings().weight
        for i, label in enumerate(labels):
            ids = tokenizer.encode(label, add_special_tokens=False).ids
            weights[first + i].copy_(weights[ids].mean(0))
    return model


def restore(path):
    tokenizer = Tokenizer.from_file(str(path / "bpe.json"))
    if "price_heads" in json.loads((path / "config.json").read_text(encoding="utf-8")):
        from .heads import VerticalReader
        return VerticalReader.load(path, tokenizer), tokenizer
    model = AutoModelForQuestionAnswering.from_pretrained(path, local_files_only=True, use_safetensors=True)
    return model, tokenizer
