"""The vault: plain .md notes on disk, indexed into SQLite, traversed with NetworkX.

Each note may start with YAML-style frontmatter:

    ---
    title: Project setup
    tags: [setup, python]
    summary: One line the retriever can inject instead of the whole note.
    pinned: false
    ---
    Body text with [[wikilinks]] to other notes and #inline-tags.

Storage (vault/.index/vault.db, rebuilt from the .md files at any time, so it is safe to delete):
  notes       one row per note: name, path, title, summary, tags, pinned, mtime
  notes_fts   SQLite FTS5 full-text index (BM25 ranking, porter stemming)
  edges       the note graph: src, dst, kind, relation, weight
                kind "link"     parsed from [[wikilinks]] in the markdown (kept so Obsidian still works)
                kind "relation" typed edges added with link_notes(); these live only in SQL
  embeddings  cached vectors per note (only if embed_model is set)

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
CREATE TABLE IF NOT EXISTS edges(
  src TEXT NOT NULL, dst TEXT NOT NULL, kind TEXT NOT NULL, relation TEXT DEFAULT '',
  weight REAL DEFAULT 1.0, created TEXT, PRIMARY KEY(src, dst, kind, relation));
CREATE INDEX IF NOT EXISTS edges_dst ON edges(dst);
CREATE TABLE IF NOT EXISTS embeddings(name TEXT PRIMARY KEY, hash TEXT, vec TEXT);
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
    SKIP_DIRS = {".obsidian", ".index", ".trash", "skills"}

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
            if changed:
                self.db.commit()
                self._graph = None
            self._load_embeddings()

    def _drop(self, name: str) -> None:
        self._x("DELETE FROM notes WHERE name=?", (name,))
        self._x("DELETE FROM notes_fts WHERE name=?", (name,))
        self._x("DELETE FROM edges WHERE src=? OR (dst=? AND kind='relation')", (name, name))
        self._x("DELETE FROM embeddings WHERE name=?", (name,))
        self._cache.pop(name, None)

    def _index(self, n: Note, mtime: float) -> None:
        self._x("DELETE FROM notes_fts WHERE name=?", (n.name,))
        self._x("INSERT OR REPLACE INTO notes VALUES(?,?,?,?,?,?,?)",
                        (n.name, str(n.path), n.title, n.summary, " ".join(sorted(n.tags)),
                         int(bool(n.meta.get("pinned"))), mtime))
        self._x("INSERT INTO notes_fts VALUES(?,?,?,?,?)",
                        (n.name, n.title, " ".join(n.tags), n.summary, n.body))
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
        toks = tokenize(query)
        if not toks:
            return {}
        q = " OR ".join(f'"{t}"' for t in toks)
        rows = self._x(
            "SELECT name, bm25(notes_fts, 0.0, 5.0, 3.0, 2.0, 1.0) FROM notes_fts WHERE notes_fts MATCH ? "
            "ORDER BY 2 LIMIT ?", (q, limit))
        return {n: -s for n, s in rows}  # FTS5 bm25: lower is better

    def search(self, query: str, k: int = 8, tags: list[str] | None = None,
               pinned: bool = False) -> list[tuple[Note, float]]:
        scores = self._fts(query)
        if scores:
            top = max(scores.values()) or 1
            scores = {n: s / top for n, s in scores.items()}
        if self._emb and self.llm:
            qv = self.llm.embed([query])[0]
            qn = math.sqrt(sum(a * a for a in qv)) or 1
            for name, v in self._emb.items():
                cos = sum(a * b for a, b in zip(qv, v)) / (qn * (math.sqrt(sum(b * b for b in v)) or 1))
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

    def context_for(self, query: str, budget_tokens: int) -> str:
        """Relevant notes packed into a token budget (full body if it fits, else summary)."""
        parts, used = [], 0
        for note, _ in self.search(query, k=12, pinned=True):
            full = note.render(full=True)
            text = full if used + approx_tokens(full) <= budget_tokens else note.render(full=False)
            if used + approx_tokens(text) > budget_tokens:
                continue
            parts.append(text); used += approx_tokens(text)
        return "\n".join(parts)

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
