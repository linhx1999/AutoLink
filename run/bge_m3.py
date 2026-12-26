"""AutoLink's SentenceTransformer encoding path with local BGE-M3 weights."""

import threading
from functools import lru_cache
from pathlib import Path

_model_lock = threading.Lock()


@lru_cache(maxsize=1)
def _load(path, max_tokens):
    if not Path(path).is_dir():
        raise FileNotFoundError(f"Set EMBEDDING_MODEL_PATH to a local BGE-M3 directory: {path}")
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(min(6, torch.get_num_threads()))
    model = SentenceTransformer(path, device="cpu")
    model.max_seq_length = max_tokens
    model.tokenizer.truncation_side = "right"
    return model


def encode_bge_m3(path, texts, max_tokens):
    """Share one CPU model across retrieval threads, as in AutoLink's ModelManager."""
    with _model_lock:
        model = _load(path, max_tokens)
        # Count unpadded tokens for cost logs and limit long batches. The checkpoint
        # handles pooling and normalization in SentenceTransformer.encode().
        lengths = model.tokenizer(texts, truncation=True, max_length=max_tokens, return_length=True)[
            "length"
        ]
        batch_size = min(32, max(1, 8192 // max(lengths)))
        vectors = model.encode(texts, convert_to_numpy=True, batch_size=batch_size)
        return vectors, sum(lengths)
