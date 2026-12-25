"""Small local LLM interface; no external API or agent tools."""

import json
from typing import Protocol
from urllib.request import Request, ProxyHandler, HTTPRedirectHandler, build_opener


class Generator(Protocol):
    def generate(self, system: str, user: str) -> str: ...


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class OllamaGenerator:
    """Send a JSON-mode chat request to the local Ollama daemon."""

    def __init__(self, model: str = "qwen2.5-coder:3b", *, timeout: float = 120) -> None:
        if not model or ":cloud" in model.lower() or "-cloud" in model.lower() or "cloud" == model.lower():
            raise ValueError("use an installed local model, not a cloud model")
        self.model = model
        self.timeout = timeout

    def generate(self, system: str, user: str) -> str:
        return self.generate_structured(system, user, "json")

    def generate_structured(self, system: str, user: str, schema: dict | str) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "format": schema,
            "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 512},
        }
        request = Request(
            "http://127.0.0.1:11434/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        # Do not route evidence through environment HTTP proxies or redirects.
        with build_opener(ProxyHandler({}), _NoRedirect()).open(request, timeout=self.timeout) as response:
            result = json.load(response)
        if result.get("done_reason") == "length":
            raise RuntimeError("model response was truncated")
        return result["message"]["content"]
