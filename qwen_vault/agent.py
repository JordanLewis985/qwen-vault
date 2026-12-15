"""Agent loop: vault-backed context + tools, including spawn_agent for subagents.

Context per request (what the model actually sees):
  1. system: base rules + QWEN.md (always loaded, like CLAUDE.md)
             + skill index (name + one-line description only, like SKILL.md)
             + retrieved vault notes relevant to the latest user message
  2. a rolling summary of older turns (older turns are archived to vault/sessions/)
  3. the recent turns verbatim
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from .config import Config
from .llm import LLM, approx_tokens
from .vault import Vault, load_skills

BASE_RULES = """You are a local assistant with a long-term memory vault of markdown notes.
- Relevant notes are shown under "Memory". Use search_memory / read_note to find more; do not guess.
- When you learn something durable (user preferences, decisions, facts about projects), save it with write_note.
  Keep notes small and focused, give each a one-line summary, and link related notes with [[Note name]].
- Skills are instruction files. When a task matches a skill's description, call load_skill first and follow it.
- For a big or separable subtask (research, reading many notes, drafting a section), call spawn_agent.
  A subagent starts with a fresh context, does the work, and returns only a short report, which keeps your
  own context small. Give it everything it needs in `task` and `context`; it cannot see this conversation.
  Several spawn_agent calls in one turn run in parallel.
- Notes form a graph. Use related_notes to explore around a note, and link_notes to record how two notes
  relate (e.g. "decided_by", "part_of", "contradicts") without editing either note.
- Keep memory clean. When a note is wrong, superseded by a newer note, or only mattered for a task that is now
  finished (e.g. an old session log you have already distilled into proper notes), call forget_note with a reason.
  Forgotten notes are archived, not destroyed, so the user can restore them. Never forget something just to save
  space if it may matter again; update it with write_note instead."""

SUBAGENT_RULES = """You are a subagent. You were given one task by a parent agent and cannot talk to the user.
Do the task using your tools, then reply with a concise final report (under ~300 words) containing only
what the parent needs: results, key facts, note names you wrote, and anything you could not do."""


def tool(name, desc, props, required=()):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": list(required)}}}


S = {"type": "string"}
TOOLS = {
    "search_memory": tool("search_memory", "Search the memory vault. Returns note names with summaries.",
                          {"query": S, "tags": {"type": "array", "items": S}}, ["query"]),
    "read_note": tool("read_note", "Read the full text of a vault note by name.", {"name": S}, ["name"]),
    "write_note": tool("write_note", "Create or update a vault note (markdown; use [[links]] and #tags).",
                       {"title": S, "body": S, "summary": S, "tags": {"type": "array", "items": S},
                        "append": {"type": "boolean", "description": "Append to an existing note instead of replacing it"}},
                       ["title", "body"]),
    "related_notes": tool("related_notes", "List notes connected to a note in the memory graph (up to 2 hops) and how.",
                          {"name": S, "depth": {"type": "integer"}}, ["name"]),
    "link_notes": tool("link_notes", "Record a typed relationship between two existing notes in the memory graph.",
                       {"src": S, "dst": S, "relation": {"type": "string", "description": "e.g. related, part_of, decided_by, contradicts"}},
                       ["src", "dst"]),
    "forget_note": tool("forget_note", "Forget an obsolete note: archive it out of memory (the user can restore it).",
                        {"name": S, "reason": {"type": "string", "description": "Why it is no longer needed"}},
                        ["name", "reason"]),
    "load_skill": tool("load_skill", "Load the full instructions of a skill by name.", {"name": S}, ["name"]),
    "spawn_agent": tool("spawn_agent", "Run a subtask in a separate Qwen chat with a fresh context; returns its final report.",
                        {"task": {"type": "string", "description": "What to do and what to report back"},
                         "context": {"type": "string", "description": "Facts the subagent needs (it cannot see this chat)"},
                         "skill": {"type": "string", "description": "Optional skill to preload"}},
                        ["task"]),
}

THINK = re.compile(r"<think>.*?</think>\s*", re.S)
TEXT_TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


class Agent:
    def __init__(self, cfg: Config, depth: int = 0, vault: Vault | None = None, log=None, name: str = "main",
                 llm: LLM | None = None):
        self.cfg, self.depth, self.name = cfg, depth, name
        self.llm = llm or LLM(cfg)
        self.vault = vault or Vault(cfg.vault, self.llm)
        self.skills = load_skills(self.vault.root)
        self.history: list[dict] = []
        self.rolling_summary = ""
        self.session_id = datetime.now().strftime("%Y-%m-%d %H%M") + "-" + uuid.uuid4().hex[:4]
        self.log = log or (lambda msg: print(msg, file=sys.stderr))

    def auto_prune(self) -> list[str]:
        """Archive notes unused for forget_after_days (called when a chat or top-level run starts)."""
        if self.depth or not self.cfg.forget_after_days:
            return []
        lines = self.vault.prune(self.cfg.forget_after_days, self.cfg.forget_folders or None)
        for line in lines:
            self.log(f"[{self.name}] {line}")
        return lines

    # ---------- prompt assembly ----------
    def tools(self) -> list[dict]:
        names = ["search_memory", "read_note", "write_note", "related_notes", "link_notes", "load_skill"]
        if self.depth == 0 and self.cfg.allow_model_forget:
            names.append("forget_note")  # only the main agent, which can see the whole conversation
        if self.depth < self.cfg.max_agent_depth:
            names.append("spawn_agent")
        return [TOOLS[n] for n in names]

    def system_prompt(self, query: str) -> str:
        parts = [SUBAGENT_RULES if self.depth else BASE_RULES]
        qmd = self.vault.root / "QWEN.md"
        if qmd.exists():
            parts.append("# QWEN.md (standing instructions)\n" + qmd.read_text(encoding="utf-8"))
        if self.skills:
            parts.append("# Skills\n" + "\n".join(f"- {s.name}: {s.description}" for s in self.skills.values()))
        mem = self.vault.context_for(query, self.cfg.memory_budget_tokens)
        if mem:
            parts.append("# Memory (retrieved for this message)\n" + mem)
        if self.rolling_summary:
            parts.append("# Earlier in this conversation\n" + self.rolling_summary)
        return "\n\n".join(parts)

    # ---------- history compaction ----------
    def _compact(self) -> None:
        total = sum(approx_tokens(json.dumps(m)) for m in self.history)
        if total <= self.cfg.history_budget_tokens or len(self.history) < 4:
            return
        # cut at a user message so tool calls/results stay paired
        cut = len(self.history) // 2
        while cut < len(self.history) and self.history[cut]["role"] != "user":
            cut += 1
        old, self.history = self.history[:cut], self.history[cut:]
        transcript = "\n".join(f"{m['role']}: {m.get('content') or json.dumps(m.get('tool_calls'))}"[:2000]
                               for m in old)
        msg = self.llm.chat([{"role": "system", "content": "Summarise this conversation excerpt in under 200 words. "
                              "Keep decisions, facts, open tasks and note names."},
                             {"role": "user", "content": transcript}])
        summary = THINK.sub("", msg.get("content") or "").strip()
        self.rolling_summary = (self.rolling_summary + "\n" + summary).strip()[-4000:]
        self.vault.write(f"Session {self.session_id}", f"## {datetime.now():%H:%M}\n{summary}",
                         tags=["session"], summary="Conversation log", folder="sessions", append=True)
        self.log(f"[{self.name}] compacted {len(old)} messages into vault/sessions")

    # ---------- tools ----------
    def run_tool(self, name: str, args: dict) -> str:
        try:
            if name == "search_memory":
                hits = self.vault.search(args["query"], k=8, tags=args.get("tags"))
                self.vault.touch(n.name for n, _ in hits)
                return "\n".join(f"- [[{n.name}]] ({', '.join(sorted(n.tags))}): {n.summary[:200]}" for n, _ in hits) or "No matches."
            if name == "read_note":
                n = self.vault.get(args["name"])
                if not n:
                    return f"No note named {args['name']!r}."
                self.vault.touch([n.name])
                rel = self.vault.related(n.name, depth=1)
                return n.render() + (f"\nConnected: {', '.join(f'[[{o}]] ({how})' for o, _, how in rel)}" if rel else "")
            if name == "related_notes":
                rel = self.vault.related(args["name"], depth=min(int(args.get("depth") or 2), 3))
                return "\n".join(f"- [[{o}]] {d} hop(s), {how}" for o, d, how in rel) or "No connected notes."
            if name == "link_notes":
                return self.vault.link(args["src"], args["dst"], args.get("relation") or "related")
            if name == "write_note":
                n = self.vault.write(args["title"], args["body"], args.get("tags"), args.get("summary", ""),
                                     append=bool(args.get("append")))
                return f"Saved [[{n.name}]] at {n.path.relative_to(self.vault.root)}"
            if name == "forget_note":
                if self.depth or not self.cfg.allow_model_forget:
                    return "forget_note is not available here."
                return self.vault.forget(args["name"], args.get("reason", ""))
            if name == "load_skill":
                s = self.skills.get(args["name"])
                return s.load() if s else f"No skill {args['name']!r}. Available: {', '.join(self.skills)}"
            if name == "spawn_agent":
                if self.depth >= self.cfg.max_agent_depth:
                    return "Max subagent depth reached; do this yourself."
                return self.spawn(args["task"], args.get("context", ""), args.get("skill", ""))
            return f"Unknown tool {name}"
        except Exception as e:  # report errors to the model rather than crash
            return f"Tool error: {type(e).__name__}: {e}"

    def spawn(self, task: str, context: str = "", skill: str = "") -> str:
        prompt = task + (f"\n\nContext from the parent agent:\n{context}" if context else "")
        if skill:
            prompt = f"First call load_skill('{skill}') and follow it.\n\n" + prompt
        self.log(f"[{self.name}] spawning subagent (depth {self.depth + 1}): {task[:80]}")
        if self.cfg.subagent_mode == "subprocess":
            # A separate OS process running its own Qwen chat. Same server, fresh context.
            env = dict(os.environ, QV_VAULT=str(self.vault.root.resolve()))
            if "_path" in self.cfg.extra:
                env["QV_CONFIG"] = self.cfg.extra["_path"]
            pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            r = subprocess.run([sys.executable, "-m", "qwen_vault", "run", "--depth", str(self.depth + 1), "-"],
                               input=prompt, capture_output=True, text=True, timeout=3600, env=env, cwd=pkg_root)
            if r.returncode:
                return f"Subagent failed: {r.stderr[-1000:]}"
            report = r.stdout.strip()
        else:
            sub = Agent(self.cfg, self.depth + 1, self.vault, self.log, name=f"{self.name}.sub", llm=self.llm)
            report = sub.ask(prompt)
        self.vault.reload()  # pick up notes the subagent wrote
        return report[:6000]

    # ---------- main loop ----------
    def ask(self, user_msg: str) -> str:
        self.history.append({"role": "user", "content": user_msg})
        self._compact()
        for _ in range(self.cfg.max_tool_steps):
            messages = [{"role": "system", "content": self.system_prompt(user_msg)}] + self.history
            msg = self.llm.chat(messages, self.tools())
            content = THINK.sub("", msg.get("content") or "")
            calls = msg.get("tool_calls") or []
            if not calls:  # fallback when the server doesn't parse Qwen's <tool_call> tags
                for i, m in enumerate(TEXT_TOOL_CALL.findall(content)):
                    try:
                        j = json.loads(m)
                        calls.append({"id": f"call_{i}", "type": "function",
                                      "function": {"name": j["name"], "arguments": json.dumps(j.get("arguments", {}))}})
                    except (json.JSONDecodeError, KeyError):
                        pass
                content = TEXT_TOOL_CALL.sub("", content)
            entry = {"role": "assistant", "content": content.strip()}
            if calls:
                entry["tool_calls"] = calls
            self.history.append(entry)
            if not calls:
                return content.strip()

            def run(c):
                args = c["function"].get("arguments") or "{}"
                args = json.loads(args) if isinstance(args, str) else args
                self.log(f"[{self.name}] tool {c['function']['name']}({json.dumps(args)[:120]})")
                return self.run_tool(c["function"]["name"], args)

            # independent calls (e.g. several spawn_agent) run in parallel
            with ThreadPoolExecutor(max_workers=4) as ex:
                results = list(ex.map(run, calls))
            for c, r in zip(calls, results):
                self.history.append({"role": "tool", "tool_call_id": c.get("id", ""),
                                     "name": c["function"]["name"], "content": r})
        return "(stopped: too many tool steps)"
