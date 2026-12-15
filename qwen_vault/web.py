"""Local web chat UI: `python -m qwen_vault web` then open http://127.0.0.1:8765

Standard library only (http.server). One page (webpage.py) talks to a small JSON API:

  GET  /                     the chat page
  GET  /api/status           model, server, note count, context window
  POST /api/chat             {"conversation": id|null, "message": text}
                             -> text/event-stream of JSON events while Qwen works:
                                {"type":"conversation","id":...}   (new conversation id)
                                {"type":"log","text":...}          tool calls, compaction, rollover, continuation
                                {"type":"reply","text":...,"session":...}
                                {"type":"error","text":...}
  POST /api/new              {} -> {"id": ...}  start a fresh conversation (memory is kept)
  GET  /api/sessions         past session notes, newest first
  GET  /api/note?name=...    one note as markdown
  GET  /api/search?q=...     memory search

Each browser tab's conversation is its own Agent (own history and session note); all of them share one
Vault and one LLM client, which are thread-safe. Requests in different conversations run in parallel;
messages within one conversation are answered one at a time.

Binds to 127.0.0.1 by default. POST endpoints require a JSON content type and a same-origin request,
so other web sites open in your browser can't drive it.
"""
from __future__ import annotations

import json
import queue
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .agent import Agent
from .config import Config
from .llm import LLM
from .vault import Vault, parse_frontmatter
from .webpage import PAGE


class Conversation:
    def __init__(self, agent: Agent):
        self.agent = agent
        self.lock = threading.Lock()
        self.sink: queue.Queue | None = None  # where this conversation's log lines go while a reply runs


class App:
    def __init__(self, cfg: Config, log=print):
        self.cfg = cfg
        self.llm = LLM(cfg)
        self.vault = Vault(cfg.vault, self.llm)
        self.convs: dict[str, Conversation] = {}
        self.lock = threading.Lock()
        self.server_log = log
        pruned = Agent(cfg, vault=self.vault, llm=self.llm, log=log).auto_prune()
        if pruned:
            log(f"archived {len(pruned)} unused note(s) at startup")

    def new_conversation(self) -> str:
        cid = uuid.uuid4().hex[:12]
        conv_holder: dict = {}

        def log(msg: str) -> None:  # agent log lines -> the browser that is waiting on this conversation
            c = conv_holder.get("c")
            if c and c.sink is not None:
                c.sink.put({"type": "log", "text": msg})
            self.server_log(f"[{cid}] {msg}")

        conv = Conversation(Agent(self.cfg, vault=self.vault, llm=self.llm, log=log, name="main"))
        conv_holder["c"] = conv
        with self.lock:
            self.convs[cid] = conv
            if len(self.convs) > 50:  # forget the oldest idle conversations (their sessions stay in the vault)
                for old in list(self.convs)[:-50]:
                    if not self.convs[old].lock.locked():
                        del self.convs[old]
        return cid

    def get(self, cid: str | None) -> tuple[str, Conversation]:
        with self.lock:
            if cid and cid in self.convs:
                return cid, self.convs[cid]
        cid = self.new_conversation()
        return cid, self.convs[cid]

    def sessions(self) -> list[dict]:
        out = []
        for name in self.vault.names():
            n = self.vault.note(name)
            if n and n.path.parent.name == "sessions":
                out.append({"name": name, "updated": str(n.meta.get("updated") or n.meta.get("created") or ""),
                            "mtime": n.path.stat().st_mtime})
        return sorted(out, key=lambda s: -s["mtime"])[:100]


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # keep the terminal quiet; agent activity is logged instead
            pass

        # ---------- helpers ----------
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _body(self) -> dict | None:
            if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                return None
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != self.headers.get("Host"):
                return None  # a different web site is trying to post to us
            n = int(self.headers.get("Content-Length") or 0)
            try:
                return json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return None

        # ---------- routes ----------
        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path in ("/", "/index.html"):
                return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            if u.path == "/api/status":
                return self._json({"model": app.cfg.model, "base_url": app.cfg.base_url,
                                   "notes": len(app.vault.names()), "context_tokens": app.cfg.context_tokens})
            if u.path == "/api/sessions":
                return self._json(app.sessions())
            if u.path == "/api/note":
                n = app.vault.get(q.get("name", ""))
                if not n:
                    return self._json({"error": "no such note"}, 404)
                return self._json({"name": n.name, "body": parse_frontmatter(n.path.read_text(encoding="utf-8"))[1]})
            if u.path == "/api/search":
                hits = app.vault.search(q.get("q", ""), k=10) if q.get("q") else []
                return self._json([{"name": n.name, "summary": n.summary[:200], "score": round(s, 2)} for n, s in hits])
            self._json({"error": "not found"}, 404)

        def do_POST(self):
            body = self._body()
            if body is None:
                return self._json({"error": "send JSON from the qwen-vault page"}, 400)
            if self.path == "/api/new":
                return self._json({"id": app.new_conversation()})
            if self.path == "/api/chat":
                return self._chat(body)
            self._json({"error": "not found"}, 404)

        def _chat(self, body: dict) -> None:
            text = str(body.get("message") or "").strip()
            if not text:
                return self._json({"error": "empty message"}, 400)
            cid, conv = app.get(body.get("conversation"))
            if not conv.lock.acquire(blocking=False):
                return self._json({"error": "still answering the previous message in this chat"}, 409)
            events: queue.Queue = queue.Queue()
            conv.sink = events

            def work():
                try:
                    reply = conv.agent.ask(text)
                    events.put({"type": "reply", "text": reply, "session": f"Session {conv.agent.session_id}"})
                except Exception as e:  # server down, bad model name, ...
                    events.put({"type": "error", "text": f"{type(e).__name__}: {e}"})
                finally:
                    events.put(None)

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            threading.Thread(target=work, daemon=True).start()
            finished = False
            try:
                self._event({"type": "conversation", "id": cid})
                while True:
                    try:
                        ev = events.get(timeout=15)
                    except queue.Empty:
                        self.wfile.write(b": keep-alive\n\n"); self.wfile.flush()
                        continue
                    if ev is None:
                        finished = True
                        break
                    self._event(ev)
            except (BrokenPipeError, ConnectionResetError):
                pass  # browser went away; the answer still lands in history and the session note
            finally:
                if finished:
                    conv.sink = None
                    conv.lock.release()
                else:  # let the reply finish in the background before the next message in this chat starts
                    threading.Thread(target=self._release, args=(conv, events), daemon=True).start()

        @staticmethod
        def _release(conv: Conversation, events: queue.Queue) -> None:
            while True:  # drain until the worker signals it is done
                if events.get() is None:
                    break
            conv.sink = None
            conv.lock.release()

        def _event(self, ev: dict) -> None:
            self.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
            self.wfile.flush()

    return Handler


def serve(cfg: Config, host: str = "127.0.0.1", port: int = 8765) -> None:
    app = App(cfg)
    httpd = ThreadingHTTPServer((host, port), make_handler(app))
    httpd.daemon_threads = True
    print(f"qwen-vault web UI: http://{host}:{port}   (model {cfg.model} @ {cfg.base_url}; Ctrl+C to stop)")
    if host not in ("127.0.0.1", "localhost", "::1"):
        print("warning: listening beyond this computer. Anyone who can reach this port can chat with your model "
              "and read your vault.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
