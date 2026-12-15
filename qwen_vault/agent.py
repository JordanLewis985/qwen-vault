"""Agent loop: vault-backed context + tools, including spawn_agent for subagents.

Context per request (what the model actually sees):
  1. system: base rules + QWEN.md (always loaded, like CLAUDE.md)
             + skill index (name + one-line description only, like SKILL.md)
             + retrieved vault notes relevant to the latest user message
  2. a rolling summary of older turns (older turns are archived to vault/sessions/)
  3. the recent turns verbatim

Staying inside the context window (context_tokens):
  - budgets for memory, history and tool results are scaled to the window, leaving reply_reserve_tokens free
  - before every request the prompt size is checked; if it would overflow, older turns are compacted first,
    and if it still won't fit the agent rolls over: it writes a handoff note to the current session note,
    starts a new session (linked to the old one in the graph) seeded with the handoff summary, and carries on
  - a reply cut off by the token limit (finish_reason "length") is continued automatically and stitched together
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
- Notes relevant to the message are under "Memory". Use search_memory / read_note for more; don't guess.
- Save durable facts (preferences, decisions, project facts) with write_note: small notes, a one-line summary,
  [[Note name]] links. Use link_notes to record how two notes relate, related_notes to explore around one.
- If a task matches a skill, call load_skill first and follow it.
- For big separable subtasks, call spawn_agent: it runs in a fresh context (it can't see this chat, so pass what
  it needs) and returns a short report. Several in one turn run in parallel.
- forget_note archives notes that are wrong, superseded, or only mattered for a finished task. Update a note
  with write_note instead if it may matter again."""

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
        self.rollovers = 0

    # ---------- token budgets (all derived from the real context window) ----------
    @property
    def window(self) -> int:
        """The real context window: config.toml's context_tokens, capped by what the server reports."""
        return self.llm.context_window

    @property
    def usable_tokens(self) -> int:
        """Prompt tokens we allow ourselves: the window minus room for the reply (at most a quarter of it)."""
        c = self.window
        return c - min(self.cfg.reply_reserve_tokens, c // 4)

    def _budget(self, configured: int, share: float) -> int:
        return max(256, min(configured, int(self.usable_tokens * share)))

    def context_report(self, query: str = "hello") -> dict:
        """Where the prompt's tokens go before any chat history (estimates, calibrated after the first request)."""
        r = self.llm.token_ratio
        t = lambda s: int(approx_tokens(s) * r)
        qmd = self.vault.root / "QWEN.md"
        skills = "\n".join(f"- {s.name}: {s.description}" for s in self.skills.values())
        mem = self.vault.context_for(query, self._budget(self.cfg.memory_budget_tokens, 0.25))
        parts = {"rules": t(SUBAGENT_RULES if self.depth else BASE_RULES),
                 "QWEN.md": t(qmd.read_text(encoding="utf-8")) if qmd.exists() else 0,
                 "skill list": t(skills), "tool definitions": t(json.dumps(self.tools())),
                 f"memory for {query!r}": t(mem)}
        return {"configured_window": self.cfg.context_tokens, "server_window": self.llm.server_context(),
                "window_used": self.window, "reply_reserve": self.window - self.usable_tokens,
                "prompt_budget": self.usable_tokens, "baseline": parts, "baseline_total": sum(parts.values()),
                "history_budget": self._budget(self.cfg.history_budget_tokens, 0.4),
                "memory_budget": self._budget(self.cfg.memory_budget_tokens, 0.25)}

    def _est(self, messages: list[dict], tools: list[dict] | None = None) -> int:
        """Estimated real prompt tokens, corrected by what the server has reported so far."""
        raw = sum(approx_tokens(json.dumps(m)) for m in messages) + (approx_tokens(json.dumps(tools)) if tools else 0)
        return int(raw * self.llm.token_ratio)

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
        mem = self.vault.context_for(query, self._budget(self.cfg.memory_budget_tokens, 0.25))
        if mem:
            parts.append("# Memory (retrieved for this message)\n" + mem)
        if self.rolling_summary:
            parts.append("# Earlier in this conversation\n" + self.rolling_summary)
        return "\n\n".join(parts)

    # ---------- history compaction ----------
    def _compact(self, force: bool = False) -> bool:
        """Summarise the older half of history into rolling_summary + the session note. True if it did."""
        total = self._est(self.history)
        if (not force and total <= self._budget(self.cfg.history_budget_tokens, 0.4)) or len(self.history) < 4:
            return False
        # cut at a user message so tool calls/results stay paired
        cut = len(self.history) // 2
        while cut < len(self.history) and self.history[cut]["role"] != "user":
            cut += 1
        if cut >= len(self.history):
            return False  # no later user message to cut at (one long tool loop): rollover handles it
        old, self.history = self.history[:cut], self.history[cut:]
        transcript = "\n".join(f"{m['role']}: {m.get('content') or json.dumps(m.get('tool_calls'))}"[:2000]
                               for m in old)[-max(1000, self.usable_tokens // 2) * 4:]
        msg = self.llm.chat([{"role": "system", "content": "Summarise this conversation excerpt in under 200 words. "
                              "Keep decisions, facts, open tasks and note names."},
                             {"role": "user", "content": transcript}])
        summary = THINK.sub("", msg.get("content") or "").strip()
        self.rolling_summary = (self.rolling_summary + "\n" + summary).strip()[-4000:]
        self.vault.write(f"Session {self.session_id}", f"## {datetime.now():%H:%M}\n{summary}",
                         tags=["session"], summary="Conversation log", folder="sessions", append=True)
        self.log(f"[{self.name}] compacted {len(old)} messages into vault/sessions")
        return True

    def _summarise_for_handoff(self) -> str:
        """Summary of the whole conversation so far, made to fit in a small request."""
        room = max(1000, self.usable_tokens // 2) * 4  # characters of transcript we can send
        lines = [f"{m['role']}: {m.get('content') or json.dumps(m.get('tool_calls'))}"[:1500] for m in self.history]
        transcript = "\n".join(lines)[-room:]
        prompt = [{"role": "system", "content":
                   "You are handing this conversation over to a fresh context. Write a handoff in under 250 words: "
                   "what the user wants, decisions and facts so far, note names involved, what was being done when "
                   "the context filled up, and the open tasks / next step. Plain text."},
                  {"role": "user", "content": ("Earlier summary:\n" + self.rolling_summary + "\n\n" if self.rolling_summary else "")
                   + "Conversation:\n" + transcript}]
        try:
            msg = self.llm.chat(prompt)
            text = THINK.sub("", msg.get("content") or "").strip()
        except Exception as e:  # never lose the conversation because the summary call failed
            self.log(f"[{self.name}] handoff summary failed ({e}); using the rolling summary")
            text = ""
        return text or self.rolling_summary or "(no summary available)"

    def rollover(self, user_msg: str) -> None:
        """The prompt can't fit even after compaction: save a handoff note, start a new session, keep going."""
        old_id = self.session_id
        summary = self._summarise_for_handoff()
        tail = "\n".join(f"- {m['role']}: {m['content'][:300]}"
                         for m in self.history[-8:] if m["role"] in ("user", "assistant") and m.get("content"))
        self.vault.write(f"Session {old_id}", f"## {datetime.now():%H:%M} handoff (context full)\n{summary}\n\n"
                         f"Last turns:\n{tail}\n", tags=["session"], summary="Conversation log",
                         folder="sessions", append=True)
        self.rollovers += 1
        self.session_id = datetime.now().strftime("%Y-%m-%d %H%M") + "-" + uuid.uuid4().hex[:4]
        self.vault.write(f"Session {self.session_id}", f"Continued from [[Session {old_id}]] after the context "
                         f"window filled up.\n\n## Handoff\n{summary}\n", tags=["session"],
                         summary="Conversation log", folder="sessions")
        self.vault.link(f"Session {self.session_id}", f"Session {old_id}", "continues")
        self.rolling_summary = summary[-4000:]
        # the new session starts with just the message being answered (tool results from this turn are
        # covered by the handoff summary; trimmed so the request is guaranteed to fit)
        self.history = [{"role": "user", "content": self._clip(user_msg, 0.3)}]
        self.log(f"[{self.name}] (context full, continued in a new session: Session {self.session_id})")

    def _clip(self, text: str, share: float, keep_end: bool = False) -> str:
        limit = int(self.usable_tokens * share / self.llm.token_ratio) * 4
        if len(text) <= limit:
            return text
        if keep_end:  # a partial reply being continued: the model needs to see where it stopped
            return f"[... {len(text) - limit} earlier characters not shown]\n" + text[-limit:]
        return text[:limit] + f"\n[... cut {len(text) - limit} characters to fit the context window]"

    def _fit(self, user_msg: str) -> list[dict]:
        """Build the request, compacting or rolling over first so it fits in the window."""
        rolled = False
        while True:
            messages = [{"role": "system", "content": self.system_prompt(user_msg)}] + self.history
            if self._est(messages, self.tools()) <= self.usable_tokens:
                return messages
            if self._compact(force=True):
                continue
            if rolled or len(self.history) <= 1:
                # one message is bigger than the window by itself (e.g. a huge paste): trim it
                last = self.history[-1]
                if last.get("content") and len(last["content"]) > 400:
                    over = self._est(messages, self.tools()) - self.usable_tokens
                    keep = max(400, len(last["content"]) - int(over / self.llm.token_ratio) * 4 - 400)
                    last["content"] = (last["content"][:keep] + f"\n[... cut {len(last['content']) - keep} "
                                       "characters to fit the context window]")
                    messages = [{"role": "system", "content": self.system_prompt(user_msg)}] + self.history
                return messages  # best effort if the system prompt alone is too big
            self.rollover(user_msg)
            rolled = True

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
            messages = self._fit(user_msg)
            msg = self.llm.chat(messages, self.tools())
            content = THINK.sub("", msg.get("content") or "")
            calls = msg.get("tool_calls") or []
            if msg.get("_finish") == "length" and not calls:
                content = self._continue(user_msg, content, msg.get("_reasoning", 0))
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
                                     "name": c["function"]["name"], "content": self._clip(r, 0.25)})
        return "(stopped: too many tool steps)"

    def _continue(self, user_msg: str, partial: str, thought: int = 0) -> str:
        """The reply hit the token limit: ask for the rest and stitch the pieces together."""
        text = partial
        for i in range(self.cfg.max_continuations):
            self.log(f"[{self.name}] reply cut off by the token limit; continuing ({i + 1})")
            ask_more = {"role": "user", "content":
                        "Your last reply was cut off. Continue exactly where it stopped, without repeating anything."}
            self.history += [{"role": "assistant", "content": self._clip(text, 0.3, keep_end=True)}, ask_more]
            before = self.rollovers
            messages = self._fit(user_msg)
            if self.rollovers != before:  # new session: give it the partial reply again so it can continue
                self.history += [{"role": "assistant", "content": self._clip(text, 0.3, keep_end=True)}, ask_more]
                messages = self._fit(user_msg)
            msg = self.llm.chat(messages)
            # drop the scaffolding so history holds one stitched reply
            if len(self.history) >= 2 and self.history[-1] is ask_more:
                del self.history[-2:]
            more = THINK.sub("", msg.get("content") or "")
            thought += msg.get("_reasoning", 0)
            text = text + more
            if msg.get("_finish") != "length":
                break
            if not more.strip():  # no progress: continuing again would only repeat this
                self.log(f"[{self.name}] continuation produced nothing; stopping")
                break
        if not text.strip():
            why = ("it spent its whole output budget thinking" if thought else "it hit the token limit before writing anything")
            text = (f"(No answer: {why}. The model's context window is {self.window} tokens and this prompt used about "
                    f"{self._est(self._fit(user_msg), self.tools())} of them. Raise the window on the server "
                    "(Ollama: OLLAMA_CONTEXT_LENGTH) or ask for a shorter answer.)")
        return text
