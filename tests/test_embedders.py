import io
from unittest.mock import patch
from urllib.error import URLError

import pytest

from neuromorphic_rag.embedders import OllamaEmbedder

TARGET = "neuromorphic_rag.embedders.urlopen"


def test_returns_embedding():
    reply = io.BytesIO(b'{"embeddings": [[0.1, 0.2, 0.3]]}')
    with patch(TARGET, return_value=reply):
        assert OllamaEmbedder()("hello") == [0.1, 0.2, 0.3]


def test_clear_error_when_ollama_is_down():
    with patch(TARGET, side_effect=URLError("refused")):
        with pytest.raises(RuntimeError, match="Is Ollama running"):
            OllamaEmbedder()("hello")