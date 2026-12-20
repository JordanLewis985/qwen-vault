"""CLI.

  python -m qwen_vault chat                 interactive chat with memory + subagents
  python -m qwen_vault web [--port 8765]    the same chat in your browser at http://127.0.0.1:8765
  python -m qwen_vault run "task"           one-shot (also how subprocess subagents run)
  python -m qwen_vault search "query"       test retrieval
  python -m qwen_vault index                rebuild index / embeddings, print stats
  python -m qwen_vault graph [--export f]   graph stats; export to .graphml/.gexf/.json for other tools
  python -m qwen_vault prune [--days N] [--dry-run]   archive notes unused for N days (default: forget_after_days)
  python -m qwen_vault forget "note" [--reason r]     archive one note now
  python -m qwen_vault restore "note"                 bring an archived note back
  python -m qwen_vault context ["query"]   context window (configured vs server) and where prompt tokens go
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
    w = sp.add_parser("web"); w.add_argument("--host", default="127.0.0.1"); w.add_argument("--port", type=int, default=8765)
    r = sp.add_parser("run"); r.add_argument("task", help="task text, or - for stdin"); r.add_argument("--depth", type=int, default=0)
    s = sp.add_parser("search"); s.add_argument("query")
    sp.add_parser("index")
    cx = sp.add_parser("context"); cx.add_argument("query", nargs="?", default="project status")
    g = sp.add_parser("graph"); g.add_argument("--export", help="write the graph to .graphml, .gexf or .json")
    p = sp.add_parser("prune"); p.add_argument("--days", type=float); p.add_argument("--dry-run", action="store_true")
    p.add_argument("--all-folders", action="store_true", help="ignore forget_folders; any unpinned note is eligible")
    f = sp.add_parser("forget"); f.add_argument("name"); f.add_argument("--reason", default="forgotten by user")
    rs = sp.add_parser("restore"); rs.add_argument("name")
    a = ap.parse_args()
    cfg = load_config(a.config)

    if a.cmd == "web":
        from .web import serve
        serve(cfg, a.host, a.port)
    elif a.cmd == "run":
        task = sys.stdin.read() if a.task == "-" else a.task
        agent = Agent(cfg, depth=a.depth, name="sub" if a.depth else "main")
        agent.auto_prune()
        print(agent.ask(task, force_vault=True))
    elif a.cmd == "prune":
        days = a.days if a.days is not None else cfg.forget_after_days
        if not days:
            sys.exit("Give --days N, or set forget_after_days in config.toml.")
        v = Agent(cfg).vault
        folders = None if a.all_folders else (cfg.forget_folders or None)
        lines = v.prune(days, folders, dry_run=a.dry_run)
        print("\n".join(lines) or f"Nothing unused for {days:g} days"
              + (f" in {', '.join(folders)}/" if folders else "") + ".")
    elif a.cmd == "forget":
        print(Agent(cfg).vault.forget(a.name, a.reason))
    elif a.cmd == "restore":
        print(Agent(cfg).vault.restore(a.name))
    elif a.cmd == "context":
        rep = Agent(cfg).context_report(a.query)
        sw = rep["server_window"]
        print(f"context window: {rep['window_used']} tokens  (config.toml: {rep['configured_window']}, "
              f"server: {sw if sw else 'unknown; Ollama reports it once the model is loaded'})")
        print(f"  kept free for the reply: {rep['reply_reserve']}   prompt budget: {rep['prompt_budget']}")
        print(f"  {rep['mode']} request before chat history: ~{rep['baseline_total']} tokens")
        for k, v in rep["baseline"].items():
            print(f"    {k:<28}{v:>6}")
        print(f"  caps: retrieved memory {rep['memory_budget']}, recent history {rep['history_budget']} "
              "(older turns move into the searchable archive)")
    elif a.cmd == "search":
        agent = Agent(cfg)
        for n, s_ in agent.vault.search(a.query):
            print(f"{s_:6.2f}  [[{n.name}]]  {n.summary[:100]}")
    elif a.cmd == "index":
        agent = Agent(cfg)
        st = agent.vault.stats()
        print(f"{st['notes']} notes, edges {st['edges']}, {len(agent.skills)} skills, "
              f"embeddings: {st['embeddings'] or 'off'}  (index: {agent.vault.root / '.index' / 'vault.db'})")
    elif a.cmd == "graph":
        import json as _json
        import networkx as nx
        v = Agent(cfg).vault
        print(_json.dumps(v.stats(), indent=2))
        if a.export:
            g = v.graph
            if a.export.endswith(".gexf"):
                nx.write_gexf(g, a.export)
            elif a.export.endswith(".json"):
                open(a.export, "w").write(_json.dumps(nx.node_link_data(g, edges="edges"), indent=1))
            else:
                nx.write_graphml(g, a.export)
            print(f"wrote {a.export}")
    else:
        agent = Agent(cfg)
        agent.auto_prune()
        print(f"qwen-vault | model {cfg.model} @ {cfg.base_url} | {len(agent.vault.names())} notes | "
              "/remember <text>, /search <q>, /vault <message>, /new, /quit")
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
