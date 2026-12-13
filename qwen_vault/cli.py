"""CLI.

  python -m qwen_vault chat                 interactive chat with memory + subagents
  python -m qwen_vault run "task"           one-shot (also how subprocess subagents run)
  python -m qwen_vault search "query"       test retrieval
  python -m qwen_vault index                rebuild index / embeddings, print stats
  python -m qwen_vault bench                compare plain chat vs vault on the same conversation
"""
from __future__ import annotations

import argparse
import sys

from .agent import Agent
from .config import load_config


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "bench":
        from .bench import main as bench
        return bench(sys.argv[2:])
    ap = argparse.ArgumentParser(prog="qwen_vault")
    ap.add_argument("--config", default=None)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("chat")
    r = sp.add_parser("run"); r.add_argument("task", help="task text, or - for stdin"); r.add_argument("--depth", type=int, default=0)
    s = sp.add_parser("search"); s.add_argument("query")
    sp.add_parser("index")
    a = ap.parse_args()
    cfg = load_config(a.config)

    if a.cmd == "run":
        task = sys.stdin.read() if a.task == "-" else a.task
        print(Agent(cfg, depth=a.depth, name="sub" if a.depth else "main").ask(task))
    elif a.cmd == "search":
        agent = Agent(cfg)
        for n, s_ in agent.vault.search(a.query):
            print(f"{s_:6.2f}  [[{n.name}]]  {n.summary[:100]}")
    elif a.cmd == "index":
        agent = Agent(cfg)
        v = agent.vault
        print(f"{len(v.notes)} notes, {sum(len(n.links) for n in v.notes.values())} links, "
              f"{len(agent.skills)} skills, embeddings: {len(v._emb) or 'off'}")
    else:
        agent = Agent(cfg)
        print(f"qwen-vault | model {cfg.model} @ {cfg.base_url} | {len(agent.vault.notes)} notes | "
              "/remember <text>, /search <q>, /new, /quit")
        while True:
            try:
                line = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line:
                continue
            if line in ("/quit", "/exit"):
                break
            if line == "/new":
                agent = Agent(cfg); print("(new conversation; memory kept)"); continue
            if line.startswith("/search "):
                for n, s_ in agent.vault.search(line[8:]):
                    print(f"  {s_:5.2f} [[{n.name}]] {n.summary[:90]}")
                continue
            if line.startswith("/remember "):
                text = line[10:]
                n = agent.vault.write(text[:60], text, tags=["remembered"], summary=text[:200], folder="memory")
                print(f"  saved [[{n.name}]]"); continue
            print("\nqwen> " + agent.ask(line))
