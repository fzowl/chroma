import functools
import json
import os
import threading
import warnings
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import MagicMock

import numpy as np
import pytest

import chromadb
from chromadb.utils.embedding_functions.voyageai_embedding_function import (
    CONTEXTUALIZED_CHUNK_SIZE,
    VoyageAIEmbeddingFunction,
    split_into_batches,
)

voyageai = pytest.importorskip("voyageai", reason="voyageai not installed")

LIVE_API_KEY = os.environ.get("VOYAGE_API_KEY") or os.environ.get(
    "CHROMA_VOYAGE_API_KEY"
)
live = pytest.mark.skipif(
    LIVE_API_KEY is None, reason="VOYAGE_API_KEY or CHROMA_VOYAGE_API_KEY not set"
)


@pytest.fixture(autouse=True)
def _api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    if LIVE_API_KEY is None:
        monkeypatch.setenv("VOYAGE_API_KEY", "pa-test")


def _fake_client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock()
    client.tokenize.side_effect = lambda texts, model: [
        ["t"] * (int(text) if text.isdigit() else 1) for text in texts
    ]
    client.embed.side_effect = lambda texts, **kwargs: SimpleNamespace(
        embeddings=[[float(text) if text.isdigit() else 0.0, 0.0] for text in texts]
    )
    monkeypatch.setattr(voyageai, "Client", lambda api_key: client)
    return client


def test_split_into_batches_respects_token_limit() -> None:
    assert split_into_batches([40, 40, 40, 10], max_tokens=100) == [(0, 2), (2, 4)]
    # exactly at the limit still fits
    assert split_into_batches([50, 50, 1], max_tokens=100) == [(0, 2), (2, 3)]


def test_split_into_batches_sends_oversized_input_alone() -> None:
    assert split_into_batches([10, 500, 10], max_tokens=100) == [(0, 1), (1, 2), (2, 3)]


def test_split_into_batches_caps_input_count() -> None:
    batches = split_into_batches([1] * 2500, max_tokens=None)
    assert batches == [(0, 1000), (1000, 2000), (2000, 2500)]
    assert split_into_batches([], max_tokens=100) == []


def test_batches_keep_input_order(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _fake_client(monkeypatch)
    ef = VoyageAIEmbeddingFunction(model_name="voyage-4-large")
    # each text is "<token count>": 4 requests of at most 120k tokens
    texts = ["70000", "70000", "50000", "60000", "60000", "1"]
    embeddings = ef(texts)
    assert [call.kwargs["texts"] for call in client.embed.call_args_list] == [
        ["70000"],
        ["70000", "50000"],
        ["60000", "60000"],
        ["1"],
    ]
    assert [float(e[0]) for e in embeddings] == [float(t) for t in texts]


def test_no_token_cap_for_voyage_code_4(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _fake_client(monkeypatch)
    ef = VoyageAIEmbeddingFunction(model_name="voyage-code-4")
    ef(["500000", "500000"])
    client.tokenize.assert_not_called()
    assert client.embed.call_count == 1


def test_contextualized_document_input_is_flat_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _fake_client(monkeypatch)
    client.contextualized_embed.side_effect = lambda inputs, **kwargs: SimpleNamespace(
        results=[SimpleNamespace(embeddings=[[1.0, 2.0]]) for _ in inputs]
    )
    ef = VoyageAIEmbeddingFunction(model_name="voyage-context-4")
    embeddings = ef(["doc one", "doc two"])
    assert len(embeddings) == 2
    kwargs = client.contextualized_embed.call_args.kwargs
    assert kwargs["inputs"] == ["doc one", "doc two"]
    assert kwargs["input_type"] == "document"
    assert kwargs["enable_auto_chunking"] is True
    assert kwargs["chunk_size"] == CONTEXTUALIZED_CHUNK_SIZE == 32_000
    client.embed.assert_not_called()


def test_contextualized_query_has_no_auto_chunking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _fake_client(monkeypatch)
    client.contextualized_embed.side_effect = lambda inputs, **kwargs: SimpleNamespace(
        results=[SimpleNamespace(embeddings=[[1.0, 2.0]]) for _ in inputs]
    )
    ef = VoyageAIEmbeddingFunction(model_name="voyage-context-4")
    ef.embed_query(["what is it"])
    kwargs = client.contextualized_embed.call_args.kwargs
    assert kwargs["inputs"] == [["what is it"]]
    assert kwargs["input_type"] == "query"
    assert "enable_auto_chunking" not in kwargs
    assert "chunk_size" not in kwargs


def test_contextualized_rejects_pre_chunked_documents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _fake_client(monkeypatch)
    ef = VoyageAIEmbeddingFunction(model_name="voyage-context-4")
    with pytest.raises(ValueError, match="flat list of strings"):
        ef([["chunk one", "chunk two"]])  # type: ignore[arg-type]
    client.contextualized_embed.assert_not_called()


def test_contextualized_rejects_documents_split_into_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _fake_client(monkeypatch)
    client.contextualized_embed.return_value = SimpleNamespace(
        results=[SimpleNamespace(embeddings=[[1.0], [2.0]])]
    )
    ef = VoyageAIEmbeddingFunction(model_name="voyage-context-4")
    with pytest.raises(ValueError, match="split into 2 chunks"):
        ef(["too long"])


def test_images_need_a_multimodal_model(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_client(monkeypatch)
    ef = VoyageAIEmbeddingFunction(model_name="voyage-4")
    with pytest.raises(ValueError, match="voyage-multimodal"):
        ef([np.zeros((2, 2, 3), dtype=np.uint8)])  # type: ignore[arg-type]


def test_output_dimension_is_sent_only_when_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _fake_client(monkeypatch)
    VoyageAIEmbeddingFunction(model_name="voyage-4")(["1"])
    assert "output_dimension" not in client.embed.call_args.kwargs
    VoyageAIEmbeddingFunction(model_name="voyage-4", output_dimension=256)(["1"])
    assert client.embed.call_args.kwargs["output_dimension"] == 256


def test_rejects_unsupported_options() -> None:
    with pytest.raises(ValueError, match="input_type"):
        VoyageAIEmbeddingFunction(model_name="voyage-4", input_type="search")
    with pytest.raises(ValueError, match="output_dimension"):
        VoyageAIEmbeddingFunction(model_name="voyage-4", output_dimension=100)


def test_missing_model_name_warns_and_keeps_default() -> None:
    with pytest.warns(DeprecationWarning, match="model_name"):
        ef = VoyageAIEmbeddingFunction()
    assert ef.model_name == "voyage-large-2"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        VoyageAIEmbeddingFunction(model_name="voyage-4")


def test_config_round_trip_keeps_output_dimension() -> None:
    ef = VoyageAIEmbeddingFunction(model_name="voyage-4", output_dimension=512)
    config = ef.get_config()
    assert config["output_dimension"] == 512
    VoyageAIEmbeddingFunction.validate_config(config)
    assert VoyageAIEmbeddingFunction.build_from_config(config).get_config() == config
    plain = VoyageAIEmbeddingFunction(model_name="voyage-4").get_config()
    assert "output_dimension" not in plain
    with pytest.raises(ValueError, match="output dimension"):
        ef.validate_config_update(config, {"output_dimension": 256})
    with pytest.raises(ValueError, match="output dimension"):
        ef.validate_config_update(config, {})


class _Recorder(BaseHTTPRequestHandler):
    requests: List[Dict[str, Any]] = []

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Recorder.requests.append(
            {"headers": dict(self.headers), "path": self.path, "body": body}
        )
        payload = json.dumps(
            {
                "object": "list",
                "data": [{"object": "embedding", "embedding": [0.1, 0.2], "index": 0}],
                "model": body["model"],
                "usage": {"total_tokens": 1},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args: Any) -> None:
        pass


def test_request_headers_identify_chroma_and_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = HTTPServer(("127.0.0.1", 0), _Recorder)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _Recorder.requests = []
    try:
        monkeypatch.setattr(
            voyageai,
            "Client",
            functools.partial(
                voyageai.Client, base_url=f"http://127.0.0.1:{server.server_port}/v1"
            ),
        )
        VoyageAIEmbeddingFunction(model_name="voyage-4-lite")(["hello"])
    finally:
        server.shutdown()
    headers = {k.lower(): v for k, v in _Recorder.requests[0]["headers"].items()}
    assert _Recorder.requests[0]["body"]["model"] == "voyage-4-lite"
    assert headers["x-voyage-model"] == "voyage-4-lite"
    assert headers["x-voyage-wrapper"] == f"chroma/{chromadb.__version__}"
    assert headers["user-agent"].startswith("voyageai-python/")


@live
def test_live_native_and_matryoshka_dimensions() -> None:
    for model in ("voyage-4-lite", "voyage-code-4", "voyage-3.5-lite"):
        ef = VoyageAIEmbeddingFunction(model_name=model)
        assert len(ef(["hello world"])[0]) == 1024
    small = VoyageAIEmbeddingFunction(model_name="voyage-4-lite", output_dimension=256)
    assert len(small(["hello world"])[0]) == 256


@live
def test_live_unknown_model_is_rejected() -> None:
    ef = VoyageAIEmbeddingFunction(model_name="voyage-does-not-exist")
    with pytest.raises(voyageai.error.InvalidRequestError, match="not supported"):
        ef(["hello world"])


@live
def test_live_contextualized_document_and_query() -> None:
    ef = VoyageAIEmbeddingFunction(model_name="voyage-context-4")
    documents = ef(["The cat sat on the mat.", "Paris is in France."])
    assert len(documents) == 2 and len(documents[0]) == 1024
    queries = ef.embed_query(["Where is Paris?"])
    assert len(queries) == 1 and len(queries[0]) == 1024


@live
def test_live_batching_splits_requests() -> None:
    ef = VoyageAIEmbeddingFunction(model_name="voyage-4-lite")
    texts = [f"document number {i}" for i in range(1100)]
    embeddings = ef(texts)
    assert len(embeddings) == 1100
    assert np.allclose(embeddings[0], ef([texts[0]])[0], atol=1e-2)
    assert np.allclose(embeddings[1099], ef([texts[1099]])[0], atol=1e-2)


@live
def test_live_multimodal_text_and_image() -> None:
    ef = VoyageAIEmbeddingFunction(model_name="voyage-multimodal-3.5")
    assert len(ef(["a red square"])[0]) == 1024
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[:, :, 0] = 255
    embeddings = ef([image, image])  # type: ignore[arg-type]
    assert len(embeddings) == 2 and len(embeddings[0]) == 1024
