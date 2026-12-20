"""Compare a plain chat (full history every turn) with qwen-vault on the same scripted conversation.

    python -m qwen_vault bench                  # both modes, default script
    python -m qwen_vault bench --mode plain     # just one
    python -m qwen_vault bench --script my.json --filler 6

A script is JSON: {"turns": ["...", ...], "recall": [{"q": "...", "expect": ["word", ...]}, ...]}
`turns` plant facts and pad the conversation; `recall` questions come at the end and are scored by
whether the answer contains every expected word (case-insensitive).

The vault run uses a throwaway copy of your vault (and its own fresh SQLite index), so it never touches your real notes.
Measured per request: prompt tokens (from the server's usage field; estimated if missing),
completion tokens and wall time. Totals include compaction and in-process subagent chat requests.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from .agent import Agent, THINK
from .config import load_config
from .llm import LLM

DEFAULT_SCRIPT = {
    "turns": [
        "Hi! Some facts about me for later: my name is Rowan, I live in Lisbon, and my dog is called Pixel.",
        "My current project is a weather station built on an ESP32. It reports to a server every 90 seconds.",
        "Decision for the project: we store readings in SQLite, not Postgres, because it runs on a Raspberry Pi 4.",
    ],
    "filler": "Explain {topic} in detail, around 300 words.",
    "filler_topics": ["how TCP congestion control works", "the history of the printing press",
                      "how vaccines train the immune system", "how a jet engine works",
                      "the rules of chess openings", "how compilers optimise loops",
                      "plate tectonics", "how public key cryptography works"],
    "recall": [
        {"q": "What is my dog's name?", "expect": ["pixel"]},
        {"q": "Which city do I live in?", "expect": ["lisbon"]},
        {"q": "Which database did we pick for the weather station, and why?", "expect": ["sqlite", "pi"]},
        {"q": "How often does the station report to the server, in seconds?", "expect": ["90"]},
    ],
}


def build_turns(script: dict, filler: int) -> tuple[list[str], list[dict]]:
    turns = list(script["turns"])
    topics = script.get("filler_topics", [])
    for i in range(min(filler, len(topics))):
        turns.append(script["filler"].format(topic=topics[i]))
    return turns, script["recall"]


def run_plain(cfg, turns, recall, log):
    llm = LLM(cfg)
    msgs = [{"role": "system", "content": "You are a helpful assistant."}]
    rows = []

    def say(text):
        msgs.append({"role": "user", "content": text})
        n = len(llm.calls)
        reply = THINK.sub("", llm.chat(msgs).get("content") or "").strip()
        msgs.append({"role": "assistant", "content": reply})
        rows.append(llm.calls[n:])
        return reply

    for t in turns:
        log(f"  plain  turn {len(rows) + 1}: {t[:60]}")
        say(t)
    answers = []
    for r in recall:
        log(f"  plain  recall: {r['q']}")
        answers.append(say(r["q"]))
    return llm, rows, answers


def run_vault(cfg, turns, recall, log, *, fresh_recall=True):
    tmp = Path(tempfile.mkdtemp(prefix="qv-bench-"))
    shutil.copytree(cfg.vault, tmp / "vault", ignore=shutil.ignore_patterns(".index", "Session *.md"))
    cfg = replace(cfg, vault=str(tmp / "vault"))
    agent = Agent(cfg, log=lambda m: log("    " + m))
    rows = []

    def say(text):
        n = len(agent.llm.calls)
        reply = agent.ask(text)
        rows.append(agent.llm.calls[n:])
        return reply

    with closing(agent.vault.db):
        for t in turns:
            log(f"  vault  turn {len(rows) + 1}: {t[:60]}")
            say(t)
        if fresh_recall:
            agent = Agent(cfg, vault=agent.vault, llm=agent.llm, log=agent.log)
        answers = []
        for r in recall:
            log(f"  vault  recall: {r['q']}")
            answers.append(say(r["q"]))
        notes = sorted(p.name for p in (tmp / "vault" / "memory").glob("*.md"))
        return agent.llm, rows, answers, tmp, notes, agent.vault.stats()


def score(answers, recall):
    return [all(e.lower() in a.lower() for e in r["expect"]) for a, r in zip(answers, recall)]


def summarise(name, llm, rows, answers, recall):
    per_turn = [sum(c["prompt_tokens"] for c in r) for r in rows]
    ok = score(answers, recall)
    return {
        "mode": name,
        "requests": len(llm.calls),
        "prompt_tokens_total": sum(c["prompt_tokens"] for c in llm.calls),
        "completion_tokens_total": sum(c["completion_tokens"] for c in llm.calls),
        "largest_prompt": max((c["prompt_tokens"] for c in llm.calls), default=0),
        "seconds_total": round(sum(c["seconds"] for c in llm.calls), 1),
        "prompt_tokens_per_turn": per_turn,
        "completion_tokens_per_turn": [sum(c["completion_tokens"] for c in r) for r in rows],
        "requests_per_turn": [len(r) for r in rows],
        "recall_correct": f"{sum(ok)}/{len(ok)}",
        "recall": [{"q": r["q"], "ok": o, "answer": a[:200]} for r, o, a in zip(recall, ok, answers)],
        "estimated_tokens": any(c["estimated"] for c in llm.calls),
    }


def compare(plain, vault):
    cumulative = 0
    saved = []
    for plain_tokens, vault_tokens in zip(plain["prompt_tokens_per_turn"], vault["prompt_tokens_per_turn"], strict=True):
        cumulative += plain_tokens - vault_tokens
        saved.append(cumulative)
    return {
        "cumulative_prompt_tokens_saved_per_turn": saved,
        "first_turn_with_prompt_savings": next((i for i, n in enumerate(saved, 1) if n > 0), None),
        "prompt_tokens_saved": cumulative,
        "chat_tokens_saved": cumulative + plain["completion_tokens_total"] - vault["completion_tokens_total"],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(prog="qwen_vault bench")
    ap.add_argument("--config")
    ap.add_argument("--mode", choices=["both", "plain", "vault"], default="both")
    ap.add_argument("--script", help="JSON script file (see module docstring)")
    ap.add_argument("--recall", choices=["same", "fresh"], default="same",
                    help="keep the conversation for token comparisons, or reset vault chat for memory recall")
    ap.add_argument("--filler", type=int, default=4, help="padding turns between facts and recall questions")
    ap.add_argument("--out", default="bench-results.json")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    script = json.loads(Path(a.script).read_text()) if a.script else DEFAULT_SCRIPT
    turns, recall = build_turns(script, a.filler)
    log = lambda m: print(m, flush=True)
    print(f"Model {cfg.model} @ {cfg.base_url}: {len(turns)} turns + {len(recall)} recall questions\n")

    results = []
    if a.mode in ("both", "plain"):
        print("Plain chat (full history every turn):")
        results.append(summarise("plain", *run_plain(cfg, turns, recall, log), recall))
    if a.mode in ("both", "vault"):
        print("\nqwen-vault (retrieved memory, compaction, tools):")
        llm, rows, answers, tmp, notes, gstats = run_vault(
            cfg, turns, recall, log, fresh_recall=a.recall == "fresh"
        )
        r = summarise("vault", llm, rows, answers, recall)
        r["notes_written"], r["vault_copy"], r["graph"] = notes, str(tmp), gstats
        r["recall_session"] = a.recall
        results.append(r)

    if a.recall == "same" and len(results) == 2:
        comparison = compare(*results)
        results[1]["comparison_with_plain"] = comparison
        print(f"\nCumulative savings (negative values mean extra tokens): "
              f"{comparison['prompt_tokens_saved']:+,} prompt, {comparison['chat_tokens_saved']:+,} prompt + completion")
        first = comparison["first_turn_with_prompt_savings"]
        print(f"First turn with cumulative prompt savings: {first if first is not None else 'none'}")

    Path(a.out).write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    keys = [("prompt tokens, total", "prompt_tokens_total"), ("largest single prompt", "largest_prompt"),
            ("completion tokens", "completion_tokens_total"), ("requests", "requests"),
            ("seconds", "seconds_total"), ("recall correct", "recall_correct")]
    print(f"{'':26}" + "".join(f"{r['mode']:>14}" for r in results))
    for label, k in keys:
        print(f"{label:26}" + "".join(f"{str(r[k]):>14}" for r in results))
    for r in results:
        print(f"\n{r['mode']} prompt tokens per turn: {r['prompt_tokens_per_turn']}")
        for x in r["recall"]:
            print(f"  [{'ok' if x['ok'] else 'MISS'}] {x['q']} -> {x['answer'][:90]!a}")
        if r.get("notes_written") is not None:
            print(f"  notes the model saved: {r['notes_written']}")
            g = r["graph"]
            print(f"  memory graph (SQLite + NetworkX): {g['notes']} notes, edges {g['edges']}, "
                  f"{g['components']} connected groups, orphans {len(g['orphans'])}")
    if any(r["estimated_tokens"] for r in results):
        print("\n(note: server sent no usage numbers, token counts are estimates)")
    print(f"\nFull results: {a.out}")
