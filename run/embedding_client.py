"""Shared CPU or HTTP embeddings for documents and retrieval queries."""
import math
import os
import threading
import time
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlparse

import telemetry


@dataclass(frozen=True)
class EmbeddingConfig:
    base_url: str
    model: str
    dimensions: int
    max_tokens: int
    backend: str = "vllm"
    model_path: str = ""

    @classmethod
    def from_env(cls):
        url = os.environ.get("EMBEDDING_BASE_URL", "").rstrip("/")
        path = Path(os.environ.get("EMBEDDING_MODEL_PATH", "/root/autodl-tmp/models/bge-m3"))
        config = cls(
            url,
            os.environ.get("EMBEDDING_MODEL", "bge-m3"),
            int(os.environ.get("EMBEDDING_DIMENSIONS", "0")),
            int(os.environ.get("EMBEDDING_MAX_TOKENS", "8192")),
            os.environ.get("EMBEDDING_BACKEND", "vllm") if url else "sentence-transformers-cpu",
            "" if url else str(path.expanduser().resolve()),
        )
        if config.dimensions < 0 or config.max_tokens <= 0:
            raise ValueError("EMBEDDING_DIMENSIONS must be >= 0 and EMBEDDING_MAX_TOKENS > 0")
        if not url and (config.dimensions not in (0, 1024) or not 2 <= config.max_tokens <= 8192):
            raise ValueError("Local BGE-M3 requires 1024 dimensions and 2 to 8192 tokens")
        if not config.model or (url and urlparse(url).scheme not in ("http", "https")):
            raise ValueError("Invalid embedding model or service URL")
        return config

    def signature(self):
        fields = asdict(self)
        if self.base_url:
            del fields["model_path"]  # Preserve existing HTTP index signatures.
        else:
            fields["encoder_version"] = version("sentence-transformers")
        return {"truncation_side": "right", **fields}


class EmbeddingClient:
    def __init__(self, config=None, client=None):
        self.config = config or EmbeddingConfig.from_env()
        if client is None and self.config.base_url:
            from openai import DefaultHttpxClient, OpenAI
            local = urlparse(self.config.base_url).hostname in ("localhost", "127.0.0.1", "::1")
            client = OpenAI(
                base_url=self.config.base_url,
                api_key=os.environ.get("EMBEDDING_API_KEY", "EMPTY"),
                max_retries=0,
                http_client=DefaultHttpxClient(trust_env=not local),
            )
        self.client = client
        self._dimension = None
        self._lock = threading.Lock()

    def embed(self, texts):
        if not texts:
            return []
        request = {
            "model": self.config.model,
            "input": texts,
            "encoding_format": "float",
            "extra_body": {
                "truncate_prompt_tokens": self.config.max_tokens,
                "truncation_side": "right",
            },
        }
        # 0 omits dimensions and uses the model's native size (1024 for BGE-M3/BGE-large-en-v1.5).
        # Non-Matryoshka models require this request field to be omitted.
        if self.config.dimensions:
            request["dimensions"] = self.config.dimensions
        output = telemetry.output_directory()
        fields = telemetry.call_metadata("embedding")
        record = telemetry.Record(
            Path(output) / "embedding_calls",
            **fields, request=telemetry.embedding_request_metadata(request),
            endpoint=self.config.base_url or self.config.backend,
            ttft_seconds=None, ttft_unavailable_reason="embedding_response_not_streamed",
        ) if output else None
        started = time.perf_counter()
        received = False
        usage = None
        api_seconds = None
        try:
            if self.config.base_url:
                response = self.client.embeddings.create(**request)
                received = True
                usage = telemetry.usage_dict(getattr(response, "usage", None))
                rows = sorted(response.data, key=lambda row: row.index)
                if [row.index for row in rows] != list(range(len(texts))):
                    raise ValueError("Embedding service returned missing or duplicate indices")
                vectors = [row.embedding for row in rows]
            else:
                from bge_m3 import encode_bge_m3

                dense, count = encode_bge_m3(self.config.model_path, texts, self.config.max_tokens)
                received = True
                usage = {"prompt_tokens": count, "total_tokens": count}
                vectors = dense.tolist()
            api_seconds = time.perf_counter() - started
            self._validate_vectors(vectors, texts)
        except BaseException as exc:
            if record:
                record.finish(
                    "returned" if received else "request_failure" if isinstance(exc, Exception) else "interrupted",
                    outcome="invalid_response" if received else "request_failure",
                    error_type=type(exc).__name__, error=str(exc), usage=usage,
                    api_seconds=api_seconds if api_seconds is not None else time.perf_counter() - started,
                )
            raise
        if record:
            record.finish("returned", outcome="success", usage=usage,
                          api_seconds=api_seconds, dimensions=len(vectors[0]))
        return vectors

    def _validate_vectors(self, vectors, texts):
        if len(vectors) != len(texts):
            raise ValueError("Embedding count differs from input count")
        dimension = len(vectors[0])
        if not dimension or any(len(v) != dimension or not all(math.isfinite(x) for x in v)
                                for v in vectors):
            raise ValueError("Embedding backend returned invalid vectors")
        expected = self.config.dimensions if self.config.base_url else 1024
        if expected and dimension != expected:
            raise ValueError("Embedding response dimension differs from configured dimensions")
        with self._lock:
            if self._dimension is not None and dimension != self._dimension:
                raise ValueError("Embedding backend changed output dimensions")
            self._dimension = dimension

    def encode(self, texts, convert_to_numpy=True):
        single = isinstance(texts, str)
        vectors = self.embed([texts] if single else texts)
        if convert_to_numpy:
            import numpy as np
            result = np.asarray(vectors, dtype=np.float32)
        else:
            result = vectors
        return result[0] if single else result
