"""Minimal OpenAI-compatible client (stdlib only)."""
from __future__ import annotations

import json
import threading
import time
import urllib.request

from .config import Config


class LLM:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.calls: list[dict] = []   # one entry per chat request: prompt/completion tokens, seconds
        self._lock = threading.Lock()

    def _post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(
            self.cfg.base_url.rstrip("/") + path,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.cfg.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        body = {"model": self.cfg.model, "messages": messages,
                "temperature": self.cfg.temperature}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        t = time.time()
        out = self._post("/chat/completions", body)
        u = out.get("usage") or {}
        with self._lock:
            self.calls.append({
                "prompt_tokens": u.get("prompt_tokens") or approx_tokens(json.dumps(messages)),
                "completion_tokens": u.get("completion_tokens") or 0,
                "estimated": not u.get("prompt_tokens"),
                "seconds": time.time() - t,
            })
        return out["choices"][0]["message"]

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        if not self.cfg.embed_model:
            return None
        out = self._post("/embeddings", {"model": self.cfg.embed_model, "input": texts})
        return [d["embedding"] for d in out["data"]]


def approx_tokens(text: str) -> int:
    """Cheap estimate (~4 chars/token). Good enough for budgeting."""
    return len(text) // 4 + 1
