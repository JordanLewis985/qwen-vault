"""Minimal OpenAI-compatible client (stdlib only)."""
from __future__ import annotations

import json
import sys
import threading
import time
import urllib.request

from .config import Config


class LLM:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.calls: list[dict] = []   # one entry per chat request: prompt/completion tokens, seconds
        self._lock = threading.Lock()
        # real tokens per estimated token, learned from the server's usage numbers (never below 1.0,
        # so budgets err on the safe side; Qwen's tokenizer often beats the 4-chars-per-token guess)
        self.token_ratio = 1.0
        self._warned = False
        self._server_ctx: int | None = None   # the window the server really runs the model with
        self._ctx_probe = True                 # False once we know the server can't tell us

    # ---------- context window ----------
    def _api_root(self) -> str:
        u = self.cfg.base_url.rstrip("/")
        return u[:-3] if u.endswith("/v1") else u

    def server_context(self) -> int | None:
        """Context length the server is actually using for this model (Ollama /api/ps), or None if unknown.
        Ollama only reports it once the model is loaded, so this is retried until it answers."""
        if self._server_ctx or not self._ctx_probe:
            return self._server_ctx
        try:
            with urllib.request.urlopen(self._api_root() + "/api/ps", timeout=3) as r:
                models = json.loads(r.read()).get("models") or []
        except Exception:  # not Ollama, or not reachable: rely on context_tokens
            self._ctx_probe = False
            return None
        want = self.cfg.model if ":" in self.cfg.model else self.cfg.model + ":latest"
        for m in models:
            if m.get("context_length") and want in (m.get("name"), m.get("model")):
                self._server_ctx = int(m["context_length"])
                if self._server_ctx < self.cfg.context_tokens:
                    print(f"note: the server runs {self.cfg.model} with a {self._server_ctx}-token context window "
                          f"(config.toml says {self.cfg.context_tokens}); using {self._server_ctx}. "
                          "For more room set OLLAMA_CONTEXT_LENGTH and restart Ollama.", file=sys.stderr)
        return self._server_ctx

    @property
    def context_window(self) -> int:
        """The window to budget for: config.toml's context_tokens, capped by what the server really uses."""
        s = self.server_context()
        return min(self.cfg.context_tokens, s) if s else self.cfg.context_tokens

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
        """Returns the assistant message. Its "_finish" key holds the finish_reason
        ("length" means the reply was cut off by max_tokens or the context window)."""
        body = {"model": self.cfg.model, "messages": messages,
                "temperature": self.cfg.temperature}
        if self.cfg.max_reply_tokens:
            body["max_tokens"] = self.cfg.max_reply_tokens
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        t = time.time()
        out = self._post("/chat/completions", body)
        u = out.get("usage") or {}
        est = approx_tokens(json.dumps(messages)) + (approx_tokens(json.dumps(tools)) if tools else 0)
        with self._lock:
            if u.get("prompt_tokens") and est > 3000 and u["prompt_tokens"] < 0.6 * est and not self._warned:
                # Ollama silently drops the start of prompts longer than its own context length
                self._warned = True
                print(f"warning: the server counted {u['prompt_tokens']} prompt tokens for a prompt of about {est}. "
                      f"Its context window is probably smaller than context_tokens = {self.cfg.context_tokens}; "
                      "raise it on the server (Ollama: OLLAMA_CONTEXT_LENGTH) or lower context_tokens.",
                      file=sys.stderr)
            elif u.get("prompt_tokens") and est > 200:
                r = u["prompt_tokens"] / est
                self.token_ratio = max(1.0, 0.7 * self.token_ratio + 0.3 * r)
            self.calls.append({
                "prompt_tokens": u.get("prompt_tokens") or est,
                "completion_tokens": u.get("completion_tokens") or 0,
                "estimated": not u.get("prompt_tokens"),
                "seconds": time.time() - t,
            })
        choice = out["choices"][0]
        msg = dict(choice.get("message") or {})
        msg["_finish"] = choice.get("finish_reason") or ""
        # thinking models: Ollama/vLLM put the reasoning in its own field; it still uses up output tokens
        msg["_reasoning"] = len(msg.pop("reasoning", None) or msg.pop("reasoning_content", None) or "")
        if self._server_ctx is None and self._ctx_probe:
            self.server_context()  # the model is loaded now, so Ollama can report its window
        return msg

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        if not self.cfg.embed_model:
            return None
        out = self._post("/embeddings", {"model": self.cfg.embed_model, "input": texts})
        return [d["embedding"] for d in out["data"]]


def approx_tokens(text: str) -> int:
    """Cheap estimate (~4 chars/token). Good enough for budgeting."""
    return len(text) // 4 + 1
