# qwen-vault

Obsidian-style memory and subagents for a local Qwen model. Notes are plain markdown; the index and the note
graph live in SQLite and are traversed with NetworkX. Python 3.11+, one dependency: `pip install -r requirements.txt`.
Works with any OpenAI-compatible server: Ollama, llama.cpp (`llama-server --jinja`), LM Studio, vLLM.

What you get:

- a markdown memory vault with a SQLite + NetworkX note graph, retrieved fresh for every message
- forgetting: notes nobody uses are archived (never deleted) and can be restored
- seamless long chats: old turns are compacted, a full context rolls over to a new session automatically, and
  replies cut off at the token limit are continued
- subagents, in parallel, for tasks that split up
- a local web chat UI (`python -m qwen_vault web`) next to the terminal chat

## Quick start

With Ollama (the default config):

```
ollama pull huihui_ai/Qwen4-abliterated:35b-a3b-UD-IQ1_S   # the default in config.toml; any Qwen tag with tool calling works
ollama pull nomic-embed-text         # optional, for semantic search; then set embed_model in config.toml
git clone <this repo> && cd qwen-vault
pip install -r requirements.txt     # networkx
```

Ollama's default context window is 4096 tokens on GPUs under 24 GB, so set `OLLAMA_CONTEXT_LENGTH` (e.g.
`setx OLLAMA_CONTEXT_LENGTH 16384`, then restart Ollama) and set `context_tokens` in `config.toml` to the same number.

To use another model, set `model` in `config.toml` to the tag `ollama list` shows. For parallel subagents, start Ollama with
`OLLAMA_NUM_PARALLEL=4`. Other servers only need `base_url` changed (see the comments in `config.toml`).

Then:

```
python -m qwen_vault chat            # chat with memory + subagents
python -m qwen_vault web             # the same chat in your browser: http://127.0.0.1:8765
python -m qwen_vault run "task"      # one-shot
python -m qwen_vault search "query"  # check what memory would be retrieved
python -m qwen_vault index           # stats; builds embeddings if embed_model is set
python -m qwen_vault context         # context window (config vs Ollama) and where prompt tokens go
python -m qwen_vault graph --export vault.graphml   # graph stats, export for Gephi/yEd/NetworkX
python -m qwen_vault prune --dry-run # which unused notes would be archived
python -m qwen_vault forget "Note"   # archive a note now; `restore "Note"` brings it back
```

Open `vault/` in Obsidian too if you like: it's just markdown, so graph view, backlinks and editing all work.

## How context stays small

Each request is built from:

| Piece | Like Claude's | Cost |
|---|---|---|
| `vault/QWEN.md` | CLAUDE.md, always loaded | keep it short |
| Skill list: name + one-line description | SKILL.md frontmatter | ~1 line per skill |
| Full skill body, via `load_skill` | SKILL.md body, on demand | only when used |
| Notes retrieved for the current message | (memory) | capped by `memory_budget_tokens` |
| Matching excerpts from older turns | chat retrieval | capped by `chat_recall_tokens` |
| Recent turns verbatim | | capped by `history_budget_tokens`; rolls over to a new session if the window fills |

Retrieval: SQLite FTS5 (BM25, stemmed) over title, tags, summary and body, plus cosine similarity if
`embed_model` is set (e.g. `nomic-embed-text` in Ollama). Then NetworkX spreads each top hit's score to notes
within 2 hops in the graph, weighted by edge weight and distance, so related notes come along even when they
share no words with the question. Notes with `pinned: true` are always included. When a note is too big for the
remaining budget, its `summary` is injected instead.

## Storage: SQLite + NetworkX

The markdown files are the source of truth for note text; `vault/.index/vault.db` holds everything else:

| Table | What |
|---|---|
| `notes` | name, path, title, summary, tags, pinned, mtime |
| `notes_fts` | FTS5 full-text index |
| `edges` | the graph: `src, dst, kind, relation, weight` |
| `embeddings` | cached vectors per note |
| `access` | created, last used, use count per note (drives forgetting) |

Edges come in two kinds. `link` edges are parsed from `[[wikilinks]]` in the markdown, so the vault still
works in Obsidian. `relation` edges are typed (`part_of`, `decided_by`, `contradicts`, ...) and live only in
SQL; Qwen adds them with the `link_notes` tool, and they survive edits to the notes. On load, the edges table
becomes a NetworkX `DiGraph` used for retrieval, `related_notes`, and `python -m qwen_vault graph`.

Indexing is incremental. Only files whose modified time changed are re-parsed. Markdown note indexes can
be rebuilt from the files. Back up `vault.db` to retain typed relations and archived chat passages.

## Web UI

```
python -m qwen_vault web                 # then open http://127.0.0.1:8765
python -m qwen_vault web --port 9000     # another port
```

A chat page served by a small local HTTP server (standard library only, no extra installs). It has:

- a message list with markdown, code blocks (with a copy button) and clickable `[[note]]` links
- live progress while Qwen works: tool calls, compaction, rollover and "continuing" notices appear above the
  reply as they happen
- **New chat**, which starts a fresh context; memory carries over as usual
- a sidebar with past session notes and a memory search; click any note to read it

Each browser tab has its own conversation. Several tabs can chat at once; they share one vault. The server
only listens on `127.0.0.1`, so nothing outside your computer can reach it, and it ignores requests from
other web sites open in your browser. Using `--host 0.0.0.0` exposes your model and vault to your network
with no password, so only do that on a network you trust.

The API is plain HTTP + JSON if you want to script it: `POST /api/chat` with
`{"conversation": id-or-null, "message": "..."}` returns a `text/event-stream` of `conversation`, `log`,
`reply` and `error` events; `POST /api/new`, `GET /api/sessions`, `GET /api/note?name=`,
`GET /api/search?q=` and `GET /api/status` do what they say. See `qwen_vault/web.py`.

## Long chats: no manual restarts

Interactive chat defaults to a plain-chat fast path. While recent history fits, ordinary messages send
only the chat history and standing instructions. The agent skips vault retrieval, tool definitions and
transcript writes on this path. When older exchanges are archived, later turns can retrieve relevant
excerpts without sending tool definitions. Memory-related questions can request retrieval earlier.

Explicit requests to save memories, use notes or delegate work enable the vault tools for that message.
Type `/vault <message>` in terminal or browser chat to enable them for any turn. `run` and subagents use
the vault tools by default. Set `plain_chat_fast_path = false` for automatic vault tools on every turn.
For durable memory across conversations, type `/remember <fact>` in terminal or browser chat to write the
text as a Markdown note without a chat-model request. Asking in natural language with “Remember that…”
lets Qwen interpret the request using the note tools. Casual early turns may end before any chat passages
move to storage.

You never need to start a new chat because the old one is full. Every request is checked against
`context_tokens` (minus `reply_reserve_tokens` kept free for the answer) before it is sent:

1. **Chat retrieval.** The agent keeps the recent exchange for follow-ups and uses
   `history_budget_tokens` (1,800 by default) as a target for additional verbatim history. Older complete
   exchanges are split into overlapping passages in SQLite. Tool results and brief greetings or thanks are
   left out of this archive. For each request, the agent retrieves up to three passages from the same
   conversation and caps them at `chat_recall_tokens` (420 by default). Set it to zero to disable excerpt
   injection. This path makes no chat-model calls to summarize history.
2. **Rollover.** If the prompt still won't fit (usually one turn with lots of tool results), the agent writes a
   handoff to the current session note (what you want, decisions, open tasks, last few turns), starts a new
   session note linked to the old one (`[[Session ...]]` plus a `continues` edge in the graph), and carries on
   with your message in a fresh context seeded with that handoff. You see one line:
   `(context full, continued in a new session: Session ...)`.
3. **Cut-off replies.** If a reply stops because it hit the token limit (`finish_reason: length`), the agent asks
   Qwen to continue where it stopped and stitches the pieces into one answer (up to `max_continuations` times).

Durable Markdown notes remain searchable across conversations. Archived chat excerpts are scoped to the active
conversation, including its rollovers. Starting a new conversation keeps access to durable Markdown notes.
Older handoff notes in `vault/sessions/` stay searchable and can age out after `forget_after_days`.

Keyword search works with SQLite alone. Set `embed_model` to an installed embedding model such as
`nomic-embed-text` to add semantic matching for newly archived passages. Qwen Vault ranks by keywords and
vector similarity, then sends only the selected text excerpts to the chat model. Older passages without
vectors remain searchable by keyword. Chat passages and their vectors live in `vault/.index/vault.db`,
outside Obsidian's Markdown views. The note-pruning settings apply to Markdown notes.

Budgets for retrieved notes, history and tool results are capped to a share of the window, so small windows
work too. Token counts are estimated, then corrected using the numbers your server reports.

**Set the window to match your server.** Ollama uses 4096 tokens by default on GPUs with under 24 GB of VRAM,
whatever the model supports, and silently drops the start of longer prompts. Either start Ollama with a bigger
window (Windows: `setx OLLAMA_CONTEXT_LENGTH 32768`, then restart Ollama; or the context slider in the Ollama
app) or set `context_tokens = 4096` in `config.toml`. If the server reports far fewer prompt tokens than were
sent, qwen-vault prints a warning telling you so.
qwen-vault also asks Ollama what window the model is really running with and budgets for the smaller of that and
`context_tokens`, so a mismatch can't overfill the prompt.

## Forgetting

Memory only grows unless something removes it, so there are two ways notes leave it. Neither deletes anything:
the note moves to `vault/archive/` (same sub-folder, with `archived` and `archived_reason` added to its
frontmatter) and drops out of the index, search and graph. `python -m qwen_vault restore "Note"` puts it back.

- **Qwen decides.** The main agent has a `forget_note(name, reason)` tool and is told to use it for notes that
  are wrong, superseded, or only mattered for a task that is finished, such as a session log it has already
  turned into proper notes. Subagents don't get it, since they can't see the conversation. Set
  `allow_model_forget = false` to turn it off.
- **Time decides.** Every time a note is read, searched for, written, or injected into context, its
  `last_accessed` time is updated. When a chat starts, notes in `forget_folders` that haven't been used for
  `forget_after_days` are archived. The default is 30 days and only `sessions/`, because session logs pile up
  as chats hand off. Add `"memory"` to the list to let unused facts age out too, or set
  `forget_after_days = 0` to turn it off. `python -m qwen_vault prune --dry-run` shows what would go;
  `--days N` and `--all-folders` override the config for one run.

Pinned notes, `QWEN.md` and skills are never forgotten. Editing a note by hand counts as using it.

## Subagents

Qwen can't "hire" agents by itself, but it can call tools, so the harness gives it a `spawn_agent(task, context, skill)`
tool. Calling it starts a separate Qwen chat on the same server with a **fresh context** (its own system prompt,
the shared vault, no parent history), runs it to completion, and returns only its final report to the parent.

- Several `spawn_agent` calls in one turn run in parallel (4 at a time).
- `max_agent_depth` limits nesting (default 2: main, sub, sub-sub).
- `subagent_mode = "subprocess"` runs each subagent as its own `python -m qwen_vault run` OS process instead of a thread.
- Subagents share the vault, so they can leave detailed findings in notes and return just the note names.

Note: parallel subagents only run in parallel if your server does (Ollama: `OLLAMA_NUM_PARALLEL`, llama.cpp: `--parallel`).

## Tools the model gets

`search_memory`, `read_note`, `write_note`, `related_notes`, `link_notes`, `forget_note`, `load_skill`, `spawn_agent`. If your server returns Qwen's raw
`<tool_call>{...}</tool_call>` text instead of parsed tool calls, the harness parses it itself. `<think>` blocks are
stripped before they go into history, so reasoning doesn't eat the context window.

## Vault layout

```
vault/
  QWEN.md                 standing instructions (always loaded)
  memory/*.md             facts, preferences, findings (frontmatter: title, tags, summary, pinned)
  sessions/*.md           conversation handoff notes
  skills/<name>/SKILL.md  frontmatter name + description; body loaded on demand
  archive/                forgotten notes (not indexed; `restore` moves them back)
  .index/vault.db         SQLite: note indexes, graph edges, embeddings, archived chat passages
```

## Benchmark: with vs without the vault

```
python -m qwen_vault bench
python -m qwen_vault bench --recall fresh
python -m unittest discover -s tests -v
```

The default benchmark runs the same scripted conversation through plain full-history chat and qwen-vault.
Both keep their active conversation through recall. The report shows cumulative prompt savings, the first
turn with a cumulative saving, combined prompt and completion savings, and recall scores.
See `bench-results.json` for per-turn tokens and request counts. Use `--recall fresh` to reset the vault
conversation before recall and test persisted memory independently. The vault run uses a temporary copy.

Use `--mode plain` or `--mode vault` for a single run, `--filler N` to pad the built-in conversation,
and `--script file.json` for a longer custom workload. Keep the plain conversation within the server's
context window for a full-history comparison. Chat totals include compaction and in-process subagents.
Embedding calls and subprocess subagent requests are outside those totals.

The offline test uses fixed model replies to check prompt overhead and long-chat break-even without Ollama.
Its token estimates measure the application paths with a controlled workload. Use a live run to measure
your server's token usage and recall.

## Chat commands

`/remember <text>` save a note, `/search <q>` test retrieval, `/new` fresh conversation (memory kept), `/quit`.

## License

MIT, see [LICENSE](LICENSE).
