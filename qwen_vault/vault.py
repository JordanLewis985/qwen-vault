"""The vault: plain .md notes on disk, indexed into SQLite, traversed with NetworkX.

Each note may start with YAML-style frontmatter:

    ---
    title: Project setup
    tags: [setup, python]
    summary: One line the retriever can inject instead of the whole note.
    pinned: false
    ---
    Body text with [[wikilinks]] to other notes and #inline-tags.

Storage (vault/.index/vault.db; note indexes can be rebuilt from Markdown):
  notes       one row per note: name, path, title, summary, tags, pinned, mtime
  notes_fts   SQLite FTS5 full-text index (BM25 ranking, porter stemming)
  edges       the note graph: src, dst, kind, relation, weight
                kind "link"     parsed from [[wikilinks]] in the markdown (kept so Obsidian still works)
                kind "relation" typed edges added with link_notes(); these live only in SQL
  embeddings  cached vectors per note (only if embed_model is set)
  access      per note: created, last_accessed, access_count (drives forgetting)
  chat_fts    older conversation passages, searchable within the originating chat

Forgetting: forget() moves a note to vault/archive/ (never a hard delete) and drops it from the
index; prune() does that for notes nobody has used in N days. Pinned notes are never forgotten.

The edges table is loaded into a NetworkX graph. Retrieval = FTS5 BM25 score
(+ cosine similarity if embeddings are on), then spreading activation over the
graph: each strong hit passes part of its score to notes within 2 hops, scaled by
edge weight and distance. Results are packed into a token budget, using `summary`
instead of the body when a note is too big.

Indexing is incremental: only files whose mtime changed are re-parsed.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import networkx as nx

from .llm import approx_tokens

WIKILINK = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]")
INLINE_TAG = re.compile(r"(?<![\w/])#([A-Za-z][\w/-]*)")
WORD = re.compile(r"[a-z0-9_]+")
STOP = set("the a an and or of to in on for is are was were be it this that with as at by from "
           "i you we they he she my your our not no do does did can will just so if then".split())


def slugify(title: str) -> str:
    s = re.sub(r"[^\w\s-]", "", title).strip()
    return re.sub(r"\s+", " ", s) or "untitled"


def tokenize(text: str) -> list[str]:
    return [w for w in WORD.findall(text.lower()) if w not in STOP and len(w) > 1]


def cosine(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        return 0.0
    norm = math.hypot(*left) * math.hypot(*right)
    return sum(a * b for a, b in zip(left, right)) / norm if norm else 0.0


def parse_frontmatter(text: str) -> tuple[dict, str]:
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end == -1:
        return {}, text
    raw, body = text[3:end].strip("\n"), text[end + 4:].lstrip("\n")
    meta: dict = {}
    key = None
    for line in raw.splitlines():
        if re.match(r"^\s+-\s+", line) and key:
            meta.setdefault(key, [])
            if isinstance(meta[key], list):
                meta[key].append(line.split("-", 1)[1].strip().strip("'\""))
            continue
        m = re.match(r"^([\w-]+):\s*(.*)$", line)
        if not m:
            continue
        key, val = m.group(1), m.group(2).strip()
        if val.startswith("[") and val.endswith("]"):
            meta[key] = [v.strip().strip("'\"") for v in val[1:-1].split(",") if v.strip()]
        elif val.lower() in ("true", "false"):
            meta[key] = val.lower() == "true"
        elif val == "":
            meta[key] = []
        else:
            meta[key] = val.strip("'\"")
    return meta, body


def dump_frontmatter(meta: dict) -> str:
    lines = ["---"]
    for k, v in meta.items():
        if isinstance(v, list):
            lines.append(f"{k}: [{', '.join(str(x) for x in v)}]")
        elif isinstance(v, bool):
            lines.append(f"{k}: {'true' if v else 'false'}")
        else:
            lines.append(f"{k}: {v}")
    lines.append("---\n")
    return "\n".join(lines)


SCHEMA = """
CREATE TABLE IF NOT EXISTS notes(
  name TEXT PRIMARY KEY, path TEXT NOT NULL, title TEXT, summary TEXT, tags TEXT,
  pinned INTEGER DEFAULT 0, mtime REAL);
CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
  name, title, tags, summary, body, tokenize='porter unicode61');
CREATE VIRTUAL TABLE IF NOT EXISTS chat_fts USING fts5(
  conversation UNINDEXED, passage, tokenize='porter unicode61');
CREATE TABLE IF NOT EXISTS chat_vectors(
  passage_id INTEGER PRIMARY KEY, conversation TEXT NOT NULL, model TEXT NOT NULL, vector TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS chat_vectors_scope ON chat_vectors(conversation, model);
CREATE TABLE IF NOT EXISTS edges(
  src TEXT NOT NULL, dst TEXT NOT NULL, kind TEXT NOT NULL, relation TEXT DEFAULT '',
  weight REAL DEFAULT 1.0, created TEXT, PRIMARY KEY(src, dst, kind, relation));
CREATE INDEX IF NOT EXISTS edges_dst ON edges(dst);
CREATE TABLE IF NOT EXISTS embeddings(name TEXT PRIMARY KEY, hash TEXT, vec TEXT);
CREATE TABLE IF NOT EXISTS access(
  name TEXT PRIMARY KEY, created REAL, last_accessed REAL, access_count INTEGER DEFAULT 0);
"""


@dataclass
class Note:
    path: Path
    name: str                 # file stem, what [[links]] and edges point at
    meta: dict
    body: str
    tags: set[str] = field(default_factory=set)

    @property
    def title(self) -> str:
        return str(self.meta.get("title") or self.name)

    @property
    def summary(self) -> str:
        if self.meta.get("summary"):
            return str(self.meta["summary"])
        para = self.body.strip().split("\n\n", 1)[0]
        return para[:400]

    def render(self, full: bool = True) -> str:
        head = f"### [[{self.name}]]"
        if self.tags:
            head += "  " + " ".join("#" + t for t in sorted(self.tags))
        return f"{head}\n{self.body.strip() if full else self.summary}\n"


def read_note_file(p: Path) -> Note:
    meta, body = parse_frontmatter(p.read_text(encoding="utf-8"))
    raw = meta.get("tags")
    tags = set(raw) if isinstance(raw, list) else ({str(raw)} if raw else set())
    tags |= set(INLINE_TAG.findall(body))
    return Note(p, p.stem, meta, body, {t for t in tags if t})


class Vault:
    SKIP_DIRS = {".obsidian", ".index", ".trash", "skills", "archive"}

    def __init__(self, root: str | Path, llm=None):
        self.root = Path(root)
        self.llm = llm
        self.lock = threading.RLock()  # parallel subagents share one vault
        (self.root / ".index").mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / ".index" / "vault.db", check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.db.execute("PRAGMA journal_mode=WAL")
        self._graph: nx.DiGraph | None = None
        self._emb: dict[str, list[float]] = {}
        self._cache: dict[str, tuple[float, Note]] = {}
        self.reload()

    def _x(self, sql: str, params=()) -> list:
        with self.lock:  # one connection shared by threads: serialise access
            return self.db.execute(sql, params).fetchall()

    # ---------- indexing (files -> SQLite) ----------
    def _files(self) -> dict[str, Path]:
        out = {}
        for p in sorted(self.root.rglob("*.md")):
            rel = p.relative_to(self.root)
            if any(part in self.SKIP_DIRS for part in rel.parts[:-1]) or rel.name == "QWEN.md":
                continue
            out[p.stem] = p
        return out

    def reload(self) -> None:
        """Incremental sync: re-index only new/changed files, drop deleted ones."""
        with self.lock:
            files = self._files()
            known = dict(self._x("SELECT name, mtime FROM notes"))
            changed = False
            for name in set(known) - set(files):
                self._drop(name); changed = True
            for name, p in files.items():
                mt = p.stat().st_mtime
                if known.get(name) != mt:
                    self._index(read_note_file(p), mt); changed = True
            # notes indexed before access tracking existed start their clock at their mtime
            self._x("INSERT OR IGNORE INTO access(name, created, last_accessed, access_count) "
                    "SELECT name, mtime, mtime, 0 FROM notes")
            self.db.commit()
            if changed:
                self._graph = None
            self._load_embeddings()

    def _drop(self, name: str) -> None:
        self._x("DELETE FROM notes WHERE name=?", (name,))
        self._x("DELETE FROM notes_fts WHERE name=?", (name,))
        self._x("DELETE FROM edges WHERE src=? OR (dst=? AND kind='relation')", (name, name))
        self._x("DELETE FROM embeddings WHERE name=?", (name,))
        self._x("DELETE FROM access WHERE name=?", (name,))
        self._cache.pop(name, None)

    def _index(self, n: Note, mtime: float) -> None:
        self._x("DELETE FROM notes_fts WHERE name=?", (n.name,))
        self._x("INSERT OR REPLACE INTO notes VALUES(?,?,?,?,?,?,?)",
                        (n.name, str(n.path), n.title, n.summary, " ".join(sorted(n.tags)),
                         int(bool(n.meta.get("pinned"))), mtime))
        self._x("INSERT INTO notes_fts VALUES(?,?,?,?,?)",
                        (n.name, n.title, " ".join(n.tags), n.summary, n.body))
        # new notes start their "last used" clock at the file's mtime; existing rows are kept
        self._x("INSERT OR IGNORE INTO access(name, created, last_accessed, access_count) VALUES(?,?,?,0)",
                (n.name, mtime, mtime))
        # link edges are owned by the file: replace them; relation edges are left alone
        self._x("DELETE FROM edges WHERE src=? AND kind='link'", (n.name,))
        for dst in {m.strip() for m in WIKILINK.findall(n.body)}:
            if dst and dst != n.name:
                self._x("INSERT OR IGNORE INTO edges(src,dst,kind,weight,created) VALUES(?,?,'link',1.0,?)",
                                (n.name, dst, datetime.now().isoformat(timespec="seconds")))
        self._cache[n.name] = (mtime, n)

    def _load_embeddings(self) -> None:
        if not (self.llm and self.llm.cfg.embed_model):
            return
        have = {r[0]: r[1] for r in self._x("SELECT name, hash FROM embeddings")}
        todo = []
        for name in self.names():
            n = self.note(name)
            h = hashlib.sha1((n.title + n.summary + n.body[:2000]).encode()).hexdigest()
            if have.get(name) != h:
                todo.append((n, h))
        for i in range(0, len(todo), 32):
            batch = todo[i:i + 32]
            vecs = self.llm.embed([f"{n.title}\n{n.summary}\n{n.body[:2000]}" for n, _ in batch])
            with self.lock:
                self.db.executemany("INSERT OR REPLACE INTO embeddings VALUES(?,?,?)",
                                    [(n.name, h, json.dumps(v)) for (n, h), v in zip(batch, vecs)])
                self.db.commit()
        self._emb = {r[0]: json.loads(r[1]) for r in self._x("SELECT name, vec FROM embeddings")}

    # ---------- notes ----------
    def names(self) -> list[str]:
        return [r[0] for r in self._x("SELECT name FROM notes ORDER BY name")]

    @property
    def notes(self) -> dict[str, Note]:
        return {n: self.note(n) for n in self.names()}

    def note(self, name: str) -> Note | None:
        row = next(iter(self._x("SELECT path, mtime FROM notes WHERE name=?", (name,))), None)
        if not row:
            return None
        c = self._cache.get(name)
        if c and c[0] == row[1]:
            return c[1]
        n = read_note_file(Path(row[0]))
        self._cache[name] = (row[1], n)
        return n

    def get(self, name: str) -> Note | None:
        name = name.strip().removeprefix("[[").removesuffix("]]")
        row = next(iter(self._x("SELECT name FROM notes WHERE name=? COLLATE NOCASE OR title=? COLLATE NOCASE",
                                     (name, name))), None)
        return self.note(row[0]) if row else None

    # ---------- graph (SQLite edges -> NetworkX) ----------
    @property
    def graph(self) -> nx.DiGraph:
        with self.lock:
            if self._graph is None:
                g = nx.DiGraph()
                for name, title, tags in self._x("SELECT name, title, tags FROM notes"):
                    g.add_node(name, title=title, tags=tags, exists=True)
                for src, dst, kind, rel, w in self._x("SELECT src, dst, kind, relation, weight FROM edges"):
                    if dst not in g:
                        g.add_node(dst, exists=False)  # link to a note not written yet
                    prev = g.get_edge_data(src, dst)
                    if prev is None or w > prev["weight"]:
                        g.add_edge(src, dst, kind=kind, relation=rel, weight=w)
                self._graph = g
            return self._graph

    def link(self, src: str, dst: str, relation: str = "related", weight: float = 1.0) -> str:
        """Add a typed edge that lives only in SQL (no edit to the markdown)."""
        with self.lock:
            a, b = self.get(src), self.get(dst)
            if not a or not b:
                return f"Unknown note: {src if not a else dst!r}"
            self._x("INSERT OR REPLACE INTO edges(src,dst,kind,relation,weight,created) "
                            "VALUES(?,?,'relation',?,?,?)",
                            (a.name, b.name, relation, weight, datetime.now().isoformat(timespec="seconds")))
            self.db.commit()
            self._graph = None
            return f"Linked [[{a.name}]] -{relation}-> [[{b.name}]]"

    def related(self, name: str, depth: int = 2) -> list[tuple[str, int, str]]:
        """Notes within `depth` hops (either direction), with how they connect."""
        g = self.graph
        if name not in g:
            return []
        dist = nx.single_source_shortest_path_length(g.to_undirected(as_view=True), name, cutoff=depth)
        out = []
        for other, d in sorted(dist.items(), key=lambda x: x[1]):
            if other == name or not g.nodes[other].get("exists"):
                continue
            e = g.get_edge_data(name, other) or g.get_edge_data(other, name)
            how = (e.get("relation") or e["kind"]) if e else f"{d} hops"
            out.append((other, d, how))
        return out

    def backlinks(self, name: str) -> list[str]:
        g = self.graph
        return sorted(g.predecessors(name)) if name in g else []

    # ---------- search ----------
    def _fts(self, query: str, limit: int = 50) -> dict[str, float]:
        toks = list(dict.fromkeys(tokenize(query)))[:32]
        if not toks:
            return {}
        q = " OR ".join(f'"{t}"' for t in toks)
        rows = self._x(
            "SELECT name, bm25(notes_fts, 0.0, 5.0, 3.0, 2.0, 1.0) FROM notes_fts WHERE notes_fts MATCH ? "
            "ORDER BY 2 LIMIT ?", (q, limit))
        return {n: -s for n, s in rows}  # FTS5 bm25: lower is better

    def search(self, query: str, k: int = 8, tags: list[str] | None = None,
               pinned: bool = False, *, query_vector: list[float] | None = None) -> list[tuple[Note, float]]:
        scores = self._fts(query)
        if scores:
            top = max(scores.values()) or 1
            scores = {n: s / top for n, s in scores.items()}
        if self._emb and self.llm:
            qv = self.llm.embed([query])[0] if query_vector is None else query_vector
            for name, v in self._emb.items():
                cos = cosine(qv, v)
                if cos > 0.3:
                    scores[name] = scores.get(name, 0) + cos
        # spreading activation over the NetworkX graph: up to 2 hops from the top hits
        g, ug = self.graph, self.graph.to_undirected(as_view=True)
        boost: dict[str, float] = defaultdict(float)
        for name, s in sorted(scores.items(), key=lambda x: -x[1])[:5]:
            if name not in g:
                continue
            for other, d in nx.single_source_shortest_path_length(ug, name, cutoff=2).items():
                if other == name or not g.nodes[other].get("exists"):
                    continue
                e = g.get_edge_data(name, other) or g.get_edge_data(other, name) or {"weight": 1.0}
                boost[other] += s * (0.3 if d == 1 else 0.1) * e["weight"]
        for n, b in boost.items():
            scores[n] = scores.get(n, 0) + b
        if pinned:
            for (n,) in self._x("SELECT name FROM notes WHERE pinned=1"):
                scores[n] = scores.get(n, 0) + 10
        res = [(self.note(n), s) for n, s in scores.items()]
        res = [(n, s) for n, s in res if n]
        if tags:
            res = [(n, s) for n, s in res if n.tags & set(tags)]
        return sorted(res, key=lambda x: -x[1])[:k]

    def context_for(self, query: str, budget_tokens: int, *, query_vector: list[float] | None = None) -> str:
        """Relevant notes packed into a token budget (full body if it fits, else summary)."""
        parts, used, injected = [], 0, []
        for note, _ in self.search(query, k=4, pinned=True, query_vector=query_vector):
            full = note.render(full=True)
            text = full if used + approx_tokens(full) <= budget_tokens else note.render(full=False)
            if used + approx_tokens(text) > budget_tokens:
                continue
            parts.append(text); used += approx_tokens(text)
            injected.append(note.name)
        self.touch(injected)
        return "\n".join(parts)

    def archive_turns(self, conversation: str, turns: list[str]) -> None:
        """Index passages with overlap so a fact can span a chunk boundary."""
        passages = []
        for turn in turns:
            for start in range(0, len(turn), 800):
                passages.append(turn[start:start + 960])
                if start + 960 >= len(turn):
                    break
        batches = [passages[start:start + 32] for start in range(0, len(passages), 32)]
        encoded = [(batch, self._optional_embeddings(batch)) for batch in batches]
        if not encoded:
            return
        with self.lock, self.db:
            for batch, vectors in encoded:
                for i, passage in enumerate(batch):
                    cursor = self.db.execute("INSERT INTO chat_fts VALUES (?, ?)", (conversation, passage))
                    if i < len(vectors):
                        self.db.execute("INSERT INTO chat_vectors VALUES (?, ?, ?, ?)",
                                        (cursor.lastrowid, conversation, self.llm.cfg.embed_model,
                                         json.dumps(vectors[i])))

    def _optional_embeddings(self, texts: list[str]) -> list[list[float]]:
        if not self.llm or not self.llm.cfg.embed_model:
            return []
        try:
            vectors = self.llm.embed(texts)
            return vectors if vectors and len(vectors) == len(texts) else []
        except (OSError, ValueError, KeyError):
            return []  # keyword retrieval still works when embeddings are unavailable

    def prompt_context(self, query: str, conversation: str, note_budget: int, chat_budget: int) -> tuple[str, str]:
        # Use one query embedding for both note and transcript retrieval.
        vectors = self._optional_embeddings([query[:1200] + query[1200:][-800:]]) if self._emb or (
            chat_budget > 0 and self.llm and self.llm.cfg.embed_model and self._x(
                "SELECT 1 FROM chat_vectors WHERE conversation = ? AND model = ? LIMIT 1",
                (conversation, self.llm.cfg.embed_model),
            )
        ) else []
        vector = vectors[0] if vectors else []
        return (
            self.context_for(query, note_budget, query_vector=vector),
            self.chat_context(conversation, query, chat_budget, vector),
        )

    def chat_context(self, conversation: str, query: str, budget_tokens: int,
                     query_vector: list[float] | None = None) -> str:
        if budget_tokens <= 0:
            return ""
        terms = list(dict.fromkeys(tokenize(query)))[:24]
        passages = {}
        scores = defaultdict(float)
        if terms:
            match = " OR ".join(f'"{word}"' for word in terms)
            rows = self._x(
                "SELECT rowid, snippet(chat_fts, 1, '', '', ' … ', 48) FROM chat_fts "
                "WHERE chat_fts MATCH ? AND conversation = ? ORDER BY rank, rowid DESC LIMIT 6",
                (match, conversation),
            )
            for rank, (rowid, excerpt) in enumerate(rows, 1):
                passages[rowid] = excerpt
                scores[rowid] += 1 / (rank + 1)
        if query_vector and self.llm:
            rows = self._x(
                "SELECT passage_id, vector FROM chat_vectors WHERE conversation = ? AND model = ?",
                (conversation, self.llm.cfg.embed_model),
            )
            ranked = sorted(((cosine(query_vector, json.loads(v)), rowid) for rowid, v in rows), reverse=True)
            for rank, (similarity, rowid) in enumerate(ranked[:6], 1):
                if similarity < 0.35:
                    break
                if rowid not in passages:
                    [(passages[rowid],)] = self._x("SELECT passage FROM chat_fts WHERE rowid = ?", (rowid,))
                scores[rowid] += 1 / (rank + 1)
        excerpts = []
        for rowid in sorted(scores, key=scores.get, reverse=True):
            entry = f"- {passages[rowid]}\n"
            cost = approx_tokens(entry)
            if cost <= budget_tokens and entry not in excerpts:
                excerpts.append(entry)
                budget_tokens -= cost
                if len(excerpts) == 3:
                    break
        return "".join(excerpts)

    # ---------- access tracking + forgetting ----------
    def touch(self, names) -> None:
        """Record that notes were used (read, searched for, or injected into context)."""
        now = time.time()
        with self.lock:
            self.db.executemany("UPDATE access SET last_accessed=?, access_count=access_count+1 WHERE name=?",
                                [(now, n) for n in set(names)])
            self.db.commit()

    def access_info(self, name: str) -> tuple[float, float, int] | None:
        row = next(iter(self._x("SELECT created, last_accessed, access_count FROM access WHERE name=?", (name,))), None)
        return tuple(row) if row else None

    def forget(self, name: str, reason: str = "") -> str:
        """Move a note to vault/archive/ (same sub-folder) and drop it from the index and graph."""
        with self.lock:
            n = self.get(name)
            if not n:
                return f"No note named {name!r}."
            if n.meta.get("pinned"):
                return f"[[{n.name}]] is pinned; unpin it (pinned: false) before forgetting it."
            rel = n.path.relative_to(self.root)
            dest = self.root / "archive" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                dest = dest.with_name(f"{dest.stem} ({datetime.now():%Y-%m-%d %H%M%S}){dest.suffix}")
            meta, body = parse_frontmatter(n.path.read_text(encoding="utf-8"))
            meta["archived"] = datetime.now().isoformat(timespec="seconds")
            if reason:
                meta["archived_reason"] = reason.replace("\n", " ")[:200]
            dest.write_text(dump_frontmatter(meta) + body, encoding="utf-8")
            n.path.unlink()
            self._drop(n.name)
            # relation edges pointing at it die with it; [[links]] in other notes stay (Obsidian shows them unresolved)
            self.db.commit()
            self._graph = None
            self._emb.pop(n.name, None)
            return f"Forgot [[{n.name}]] (archived to {dest.relative_to(self.root).as_posix()})"

    def restore(self, name: str) -> str:
        """Move an archived note back to where it was."""
        with self.lock:
            arch = self.root / "archive"
            hits = [p for p in arch.rglob("*.md") if p.stem.lower() == name.strip().lower()] if arch.exists() else []
            if not hits:
                return f"No archived note named {name!r}."
            src = max(hits, key=lambda p: p.stat().st_mtime)
            dest = self.root / src.relative_to(arch)
            if dest.exists():
                return f"{dest.relative_to(self.root).as_posix()} already exists; not overwriting."
            meta, body = parse_frontmatter(src.read_text(encoding="utf-8"))
            meta.pop("archived", None); meta.pop("archived_reason", None)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text((dump_frontmatter(meta) if meta else "") + body, encoding="utf-8")
            src.unlink()
            self.reload()
            self.touch([dest.stem])
            return f"Restored [[{dest.stem}]] to {dest.relative_to(self.root).as_posix()}"

    def stale(self, days: float, folders: list[str] | None = None) -> list[tuple[str, float]]:
        """Unpinned notes not used for `days` days (optionally only in some top-level folders),
        oldest first, with their idle time in days."""
        cutoff = time.time() - days * 86400
        out = []
        for name, path, last in self._x(
                "SELECT n.name, n.path, COALESCE(a.last_accessed, n.mtime) FROM notes n "
                "LEFT JOIN access a ON a.name = n.name WHERE n.pinned = 0"):
            p = Path(path)
            # a hand-edited file counts as used
            last = max(last or 0, p.stat().st_mtime if p.exists() else 0)
            if last >= cutoff:
                continue
            if folders:
                top = p.relative_to(self.root).parts[0] if len(p.relative_to(self.root).parts) > 1 else ""
                if top not in folders:
                    continue
            out.append((name, (time.time() - last) / 86400))
        return sorted(out, key=lambda x: -x[1])

    def prune(self, days: float, folders: list[str] | None = None, dry_run: bool = False) -> list[str]:
        """Archive every stale note. Returns one line per note."""
        lines = []
        for name, idle in self.stale(days, folders):
            if dry_run:
                lines.append(f"would forget [[{name}]] (unused {idle:.0f} days)")
            else:
                lines.append(self.forget(name, f"unused for {idle:.0f} days"))
        return lines

    # ---------- writing ----------
    def write(self, title: str, body: str, tags: list[str] | None = None, summary: str = "",
              folder: str = "memory", append: bool = False) -> Note:
        with self.lock:
            existing = self.get(title)
            if existing and append:
                path = existing.path
                meta, old = parse_frontmatter(path.read_text(encoding="utf-8"))
                meta["tags"] = sorted(set(meta.get("tags") or []) | set(tags or []))
                if summary:
                    meta["summary"] = summary
                meta["updated"] = datetime.now().isoformat(timespec="seconds")
                path.write_text(dump_frontmatter(meta) + old.rstrip() + "\n\n" + body.strip() + "\n", encoding="utf-8")
            else:
                path = existing.path if existing else self.root / folder / f"{slugify(title)}.md"
                path.parent.mkdir(parents=True, exist_ok=True)
                meta = {"title": title, "tags": sorted(set(tags or [])),
                        "created": datetime.now().isoformat(timespec="seconds")}
                if summary:
                    meta["summary"] = summary.replace("\n", " ")
                path.write_text(dump_frontmatter(meta) + body.strip() + "\n", encoding="utf-8")
            self.reload()
            self.touch([path.stem])
            return self.note(path.stem)

    def stats(self) -> dict:
        g = self.graph
        real = g.subgraph(n for n, d in g.nodes(data=True) if d.get("exists"))
        kinds = dict(self._x("SELECT kind, COUNT(*) FROM edges GROUP BY kind"))
        cent = nx.degree_centrality(real) if len(real) > 1 else {}
        return {"notes": real.number_of_nodes(), "edges": kinds,
                "unwritten_link_targets": g.number_of_nodes() - real.number_of_nodes(),
                "components": nx.number_weakly_connected_components(real) if len(real) else 0,
                "orphans": sorted(n for n in real if real.degree(n) == 0),
                "most_connected": sorted(cent, key=lambda n: -cent[n])[:5],
                "embeddings": len(self._emb)}


@dataclass
class Skill:
    name: str
    description: str
    path: Path

    def load(self) -> str:
        return parse_frontmatter(self.path.read_text(encoding="utf-8"))[1]


def load_skills(vault_root: Path) -> dict[str, Skill]:
    """skills/<name>/SKILL.md, same shape as Claude's: frontmatter name + description, body loaded on demand."""
    out = {}
    for p in sorted((vault_root / "skills").glob("*/SKILL.md")):
        meta, _ = parse_frontmatter(p.read_text(encoding="utf-8"))
        name = str(meta.get("name") or p.parent.name)
        out[name] = Skill(name, str(meta.get("description", "")), p)
    return out
