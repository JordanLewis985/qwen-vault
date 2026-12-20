"""Configuration: config.toml next to the vault, overridable by env vars."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    # Any OpenAI-compatible server works:
    #   Ollama     http://localhost:11434/v1
    #   llama.cpp  http://localhost:8080/v1   (llama-server --jinja)
    #   LM Studio  http://localhost:1234/v1
    #   vLLM       http://localhost:8000/v1   (--enable-auto-tool-choice --tool-call-parser hermes)
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "local"
    model: str = "huihui_ai/Qwen4-abliterated:35b-a3b-UD-IQ1_S"
    embed_model: str = ""          # e.g. "nomic-embed-text"; empty = keyword search only
    vault: str = "vault"
    context_tokens: int = 32768    # the model's context window: MUST match the server (Ollama: OLLAMA_CONTEXT_LENGTH)
    reply_reserve_tokens: int = 4096   # kept free in the window for the model's reply
    max_reply_tokens: int = 0      # sent as max_tokens if > 0; 0 = server default
    max_continuations: int = 4     # a reply cut off by the token limit is continued up to this many times
    memory_budget_tokens: int = 4000   # max tokens of retrieved notes injected per turn
    history_budget_tokens: int = 1800  # target for recent verbatim history
    chat_recall_tokens: int = 420     # maximum older-chat excerpts injected per request
    plain_chat_fast_path: bool = True  # enable vault tools on explicit requests and matching task cues
    max_agent_depth: int = 2       # subagents may spawn subagents this many levels deep
    max_tool_steps: int = 12       # tool calls per turn before the agent must answer
    subagent_mode: str = "inprocess"   # "inprocess" or "subprocess"
    temperature: float = 0.6
    # Forgetting. Notes nobody has read, searched for or had injected into context for this many days are
    # moved to vault/archive/ when a chat starts (0 = never). Only notes in forget_folders are eligible;
    # pinned notes never are. allow_model_forget gives the main agent a forget_note tool.
    forget_after_days: float = 0
    forget_folders: list = field(default_factory=lambda: ["sessions"])
    allow_model_forget: bool = True
    extra: dict = field(default_factory=dict)


def load_config(path: str | None = None) -> Config:
    cfg = Config()
    p = Path(path or os.environ.get("QV_CONFIG", "config.toml"))
    if p.exists():
        cfg.extra["_path"] = str(p.resolve())
        data = tomllib.loads(p.read_text(encoding="utf-8"))
        for k, v in data.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
            else:
                cfg.extra[k] = v
    for k in Config.__dataclass_fields__:
        env = os.environ.get("QV_" + k.upper())
        if env is not None:
            cur = getattr(cfg, k)
            if isinstance(cur, list):
                setattr(cfg, k, [x.strip() for x in env.split(",") if x.strip()])
            elif isinstance(cur, bool):
                setattr(cfg, k, env.lower() in ("1", "true", "yes"))
            elif not isinstance(cur, dict):
                setattr(cfg, k, type(cur)(env))
    return cfg
