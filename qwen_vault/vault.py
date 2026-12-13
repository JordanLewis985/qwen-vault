"""The vault: a folder of plain .md notes, Obsidian-compatible.

Each note may start with YAML-style frontmatter:

    ---
    title: Project setup
    tags: [setup, python]
    summary: One line the retriever can inject instead of the whole note.
    pinned: false
    ---
    Body text with [[wikilinks]] to other notes and #inline-tags.

Retrieval = BM25 keyword score (+ cosine similarity if an embedding model is
configured) + a boost for notes linked to/from the top hits. Results are packed
into a token budget, using `summary` instead of the body when a note is too big.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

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


@dataclass
class Note:
    path: Path
    name: str                 # file stem, what [[links]] point at
    meta: dict
    body: str
    links: set[str] = field(default_factory=set)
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


class Vault:
    SKIP_DIRS = {".obsidian", ".index", ".trash", "skills"}

    def __init__(self, root: str | Path, llm=None):
        self.root = Path(root)
        self.llm = llm
        self.notes: dict[str, Note] = {}
        self.backlinks: dict[str, set[str]] = defaultdict(set)
        self._df: Counter = Counter()
        self._tf: dict[str, Counter] = {}
        self._len: dict[str, int] = {}
        self._emb: dict[str, list[float]] = {}
        self.lock = threading.RLock()  # parallel subagents share one vault
        self.reload()

    # ---------- loading / indexing ----------
    def reload(self) -> None:
        with self.lock:
            self._reload()

    def _reload(self) -> None:
        self.notes.clear(); self.backlinks.clear(); self._df.clear(); self._tf.clear(); self._len.clear()
        for p in sorted(self.root.rglob("*.md")):
            rel = p.relative_to(self.root)
            if any(part in self.SKIP_DIRS for part in rel.parts[:-1]) or rel.name == "QWEN.md":
                continue
            self._add(p)
        for n in self.notes.values():
            for l in n.links:
                self.backlinks[l].add(n.name)
        self._load_embeddings()

    def _add(self, p: Path) -> Note:
        meta, body = parse_frontmatter(p.read_text(encoding="utf-8"))
        tags = set(meta.get("tags") or []) if isinstance(meta.get("tags"), list) else {str(meta.get("tags"))}
        tags |= set(INLINE_TAG.findall(body))
        links = {m.strip() for m in WIKILINK.findall(body)}
        n = Note(p, p.stem, meta, body, links, {t for t in tags if t})
        self.notes[n.name] = n
        toks = tokenize(f"{n.title} {n.title} {' '.join(n.tags)} {n.summary} {body}")
        tf = Counter(toks)
        self._tf[n.name], self._len[n.name] = tf, len(toks)
        self._df.update(tf.keys())
        return n

    def _emb_cache(self) -> Path:
        return self.root / ".index" / "embeddings.json"

    def _load_embeddings(self) -> None:
        if not (self.llm and self.llm.cfg.embed_model):
            return
        cache = {}
        if self._emb_cache().exists():
            cache = json.loads(self._emb_cache().read_text())
        todo, out = [], {}
        for n in self.notes.values():
            h = hashlib.sha1((n.title + n.summary + n.body[:2000]).encode()).hexdigest()
            if cache.get(n.name, {}).get("h") == h:
                out[n.name] = cache[n.name]
            else:
                todo.append((n, h))
        for i in range(0, len(todo), 32):
            batch = todo[i:i + 32]
            vecs = self.llm.embed([f"{n.title}\n{n.summary}\n{n.body[:2000]}" for n, _ in batch])
            for (n, h), v in zip(batch, vecs):
                out[n.name] = {"h": h, "v": v}
        self._emb_cache().parent.mkdir(exist_ok=True)
        self._emb_cache().write_text(json.dumps(out))
        self._emb = {k: v["v"] for k, v in out.items()}

    # ---------- search ----------
    def _bm25(self, q: list[str], k1=1.5, b=0.75) -> dict[str, float]:
        N = max(len(self.notes), 1)
        avg = sum(self._len.values()) / N if self._len else 1
        scores: dict[str, float] = defaultdict(float)
        for t in set(q):
            df = self._df.get(t)
            if not df:
                continue
            idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
            for name, tf in self._tf.items():
                f = tf.get(t)
                if f:
                    scores[name] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * self._len[name] / avg))
        return scores

    def search(self, query: str, k: int = 8, tags: list[str] | None = None, pinned: bool = False) -> list[tuple[Note, float]]:
        scores = self._bm25(tokenize(query))
        if scores:
            top = max(scores.values())
            scores = {n: s / top for n, s in scores.items()}
        if self._emb and self.llm:
            qv = self.llm.embed([query])[0]
            for name, v in self._emb.items():
                cos = sum(a * b for a, b in zip(qv, v)) / (
                    math.sqrt(sum(a * a for a in qv)) * math.sqrt(sum(b * b for b in v)) + 1e-9)
                if cos > 0.3:
                    scores[name] = scores.get(name, 0) + cos
        # graph boost: neighbours of strong hits get a share of their score
        for name, s in sorted(scores.items(), key=lambda x: -x[1])[:5]:
            for nb in self.notes[name].links | self.backlinks.get(name, set()):
                if nb in self.notes:
                    scores[nb] = scores.get(nb, 0) + 0.3 * s
        for n in self.notes.values() if pinned else ():
            if n.meta.get("pinned"):
                scores[n.name] = scores.get(n.name, 0) + 10
        res = [(self.notes[n], s) for n, s in scores.items() if n in self.notes]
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

    # ---------- reading / writing ----------
    def get(self, name: str) -> Note | None:
        name = name.strip().removeprefix("[[").removesuffix("]]")
        if name in self.notes:
            return self.notes[name]
        low = {k.lower(): v for k, v in self.notes.items()}
        return low.get(name.lower()) or next(
            (n for n in self.notes.values() if n.title.lower() == name.lower()), None)

    def write(self, title: str, body: str, tags: list[str] | None = None, summary: str = "",
              folder: str = "memory", append: bool = False) -> Note:
        with self.lock:
            return self._write(title, body, tags, summary, folder, append)

    def _write(self, title, body, tags, summary, folder, append) -> Note:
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
        return self.notes[path.stem]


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
