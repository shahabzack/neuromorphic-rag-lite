"""Embedder adapters for NeuromorphicMemory."""
import json
from typing import List
from urllib.error import URLError
from urllib.request import Request, urlopen


class OllamaEmbedder:
    """Embed text using a model served by a local Ollama instance."""

    def __init__(self, model: str = "qwen3-embedding:0.6b",
                 host: str = "http://localhost:11434", timeout: float = 60.0):
        self.model = model
        self.url = f"{host.rstrip('/')}/api/embed"
        self.timeout = timeout

    def __call__(self, text: str) -> List[float]:
        body = json.dumps({"model": self.model, "input": text}).encode()
        request = Request(self.url, data=body,
                          headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.load(response)["embeddings"][0]
        except URLError as error:
            raise RuntimeError(
                f"Ollama request failed. Is Ollama running, and have you run "
                f"'ollama pull {self.model}'? Details: {error}"
            ) from error