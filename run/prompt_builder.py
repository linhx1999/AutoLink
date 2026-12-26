"""Apply BIRD's precision instruction to the original AutoLink SQL guidelines."""

import re
from functools import lru_cache
from pathlib import Path

import data_layer

BIRD_PRECISION = Path(__file__).resolve().parent / "prompts/bird_precision.md"
PRECISION_BLOCK = re.compile(r"(?m)^- Decimal Precision:\n(?:    - [^\n]+\n)+(?=\n)")


def prompt_hashes(dataset):
    if dataset != "bird":
        return {}
    return {"run/prompts/bird_precision.md": data_layer.file_hash(BIRD_PRECISION)}


@lru_cache(maxsize=4)
def _bird_guidelines(guidelines, mtime):
    precision = BIRD_PRECISION.read_text(encoding="utf-8").rstrip()
    adapted, count = PRECISION_BLOCK.subn(lambda _: precision + "\n", guidelines)
    if count != 1 or not precision:
        raise ValueError("Expected one decimal precision block and a nonempty BIRD replacement")
    return adapted


def sql_guidelines(guidelines):
    if data_layer.runtime().get("dataset") != "bird":
        return guidelines
    return _bird_guidelines(guidelines, BIRD_PRECISION.stat().st_mtime_ns)
