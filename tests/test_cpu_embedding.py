"""Offline checks for the AutoLink dense embedding interface."""

import os
import sys
import unittest
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "run"))
from embedding_client import EmbeddingClient, EmbeddingConfig


@patch.dict(os.environ, {}, clear=True)
class EmbeddingTest(unittest.TestCase):
    def test_cpu_default_and_index_identity(self):
        cpu = EmbeddingConfig.from_env()
        self.assertEqual(cpu.backend, "sentence-transformers-cpu")
        self.assertEqual(cpu.max_tokens, 8192)
        self.assertEqual(cpu.model, "bge-m3")
        self.assertEqual(cpu.base_url, "")
        original = cpu.signature()
        self.assertEqual(original["encoder_version"], version("sentence-transformers"))
        os.environ["EMBEDDING_MODEL_PATH"] = "other-bge-m3"
        self.assertNotEqual(original, EmbeddingConfig.from_env().signature())
        os.environ["EMBEDDING_BASE_URL"] = "http://localhost:9000/v1/"
        remote = EmbeddingConfig.from_env().signature()
        self.assertEqual(remote["backend"], "vllm")
        self.assertNotIn("model_path", remote)
        self.assertNotEqual(original, remote)

    def test_local_limits(self):
        for key, value in (("EMBEDDING_DIMENSIONS", "512"), ("EMBEDDING_MAX_TOKENS", "8193")):
            with (
                self.subTest(setting=key),
                patch.dict(os.environ, {key: value}),
                self.assertRaises(ValueError),
            ):
                EmbeddingConfig.from_env()

    def test_documents_and_queries_use_original_encode_on_cpu(self):
        import bge_m3

        os.environ["EMBEDDING_MODEL_PATH"] = str(ROOT)
        os.environ["EMBEDDING_MAX_TOKENS"] = "64"
        constructor = Mock()
        model = constructor.return_value
        docs = np.eye(2, 1024, dtype=np.float32)
        model.encode.side_effect = [docs, docs[:1]]
        model.tokenizer.side_effect = [{"length": [6, 4]}, {"length": [5]}]
        self.addCleanup(bge_m3._load.cache_clear)
        with patch.dict(
            sys.modules,
            {
                "sentence_transformers": SimpleNamespace(SentenceTransformer=constructor),
                "torch": SimpleNamespace(get_num_threads=lambda: 6, set_num_threads=Mock()),
            },
        ):
            client = EmbeddingClient()
            constructor.assert_not_called()
            np.testing.assert_array_equal(client.encode(["table A", "table B"]), docs)
            np.testing.assert_array_equal(EmbeddingClient().encode("question"), docs[0])
        constructor.assert_called_once_with(str(ROOT), device="cpu")
        self.assertEqual(model.max_seq_length, 64)
        self.assertEqual(model.tokenizer.truncation_side, "right")
        self.assertEqual(
            [c.args[0] for c in model.encode.call_args_list], [["table A", "table B"], ["question"]]
        )
        self.assertTrue(all(c.kwargs["convert_to_numpy"] for c in model.encode.call_args_list))

    def test_cpu_is_lazy_and_validates_shape_and_values(self):
        with patch("bge_m3.encode_bge_m3") as encode:
            client = EmbeddingClient()
            self.assertIsNone(client.client)
            self.assertEqual(client.embed([]), [])
            encode.assert_not_called()
            vectors = np.zeros((2, 1024), dtype=np.float32)
            vectors[0, 1], vectors[1, 0] = 1.0, 1.0
            encode.return_value = (vectors, 8)
            np.testing.assert_array_equal(client.encode(["first", "second"]), vectors)
            encode.assert_called_once_with(client.config.model_path, ["first", "second"], 8192)
            encode.return_value = (vectors[:1], 4)
            self.assertEqual(client.encode("first").shape, (1024,))
            for bad in (vectors, np.ones((1, 512)), np.full((1, 1024), np.nan)):
                with self.assertRaises(ValueError):
                    encode.return_value = (bad, 4)
                    client.encode("bad")

    def test_explicit_http_preserves_row_order_without_cpu_inference(self):
        os.environ["EMBEDDING_BASE_URL"] = "http://localhost:9000/v1"
        api = Mock()
        api.embeddings.create.return_value = SimpleNamespace(
            data=[SimpleNamespace(index=i, embedding=[i, 1.0]) for i in (1, 0)]
        )
        with patch("bge_m3.encode_bge_m3") as encode:
            client = EmbeddingClient(client=api)
            self.assertEqual(client.embed(["a", "b"]), [[0, 1.0], [1, 1.0]])
            encode.assert_not_called()
            self.assertNotIn("dimensions", api.embeddings.create.call_args.kwargs)
