"""Repeatable prompt accounting through the real agent and vault, with fixed model replies."""
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from qwen_vault.agent import Agent
from qwen_vault.bench import compare, run_plain, run_vault, summarise
from qwen_vault.config import Config
from qwen_vault.llm import LLM


def scripted_response(client, path, body):
    messages = body["messages"]
    message = {"content": "A fixed explanation for the benchmark. " * 70}
    if messages[-1]["content"].startswith("Give a brief reply"):
        message["content"] = "A brief reply."
    if messages[-1]["content"] == "Hi":
        message["content"] = "Hello!"
    if messages[-1]["content"] == "Where is the terrarium?":
        message["content"] = "West alcove" if "West alcove" in messages[0]["content"] else "Unknown"
    if messages[-1]["role"] == "tool":
        message["content"] = "Saved the project details."
    elif messages[-1]["content"] == "Remember my weather station uses SQLite.":
        message["content"] = "Saved the project details."
        if body.get("tools"):
            message["tool_calls"] = [{
                "id": "save", "type": "function",
                "function": {
                    "name": "write_note",
                    "arguments": '{"title":"Weather station","body":"The weather station uses SQLite."}',
                },
            }]
    return {"choices": [{"message": message, "finish_reason": "stop"}]}


class TokenBenchmarkTest(unittest.TestCase):
    def test_literal_remember_writes_a_note_without_chat_requests(self):
        with tempfile.TemporaryDirectory() as root, patch.object(
            LLM, "chat", side_effect=AssertionError("unexpected chat request")
        ):
            agent = Agent(Config(vault=root))
            with closing(agent.vault.db):
                self.assertTrue(agent.ask("/remember").startswith("Use /remember"))
                text = "The greenhouse opens at noon."
                self.assertTrue(agent.ask(f"/remember {text}").startswith("Saved [["))
                fresh = Agent(agent.cfg, vault=agent.vault)
                note = fresh.vault.get(text)
                self.assertEqual(note.body.strip(), text)
                self.assertIn("remembered", note.tags)
                self.assertEqual(agent.history, [])

    def test_scoped_save_sends_fewer_tokens_than_full_vault(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(LLM, "_post", scripted_response),
            patch.object(LLM, "server_context", return_value=None),
        ):
            totals = []
            for force_vault in (False, True):
                agent = Agent(Config(vault=str(Path(root) / str(force_vault))), log=lambda _: None)
                with closing(agent.vault.db):
                    result = agent.ask("Remember my weather station uses SQLite.", force_vault=force_vault)
                    self.assertEqual(result, "Saved the project details.")
                    self.assertIsNotNone(agent.vault.get("Weather station"))
                    self.assertEqual(len(agent.llm.calls), 2)
                    totals.append(sum(call["prompt_tokens"] for call in agent.llm.calls))
            self.assertLess(totals[0], totals[1])
            print(f"Natural-language save | scoped {totals[0]:,} vs full vault {totals[1]:,} estimated prompt tokens")

    def test_brief_chat_uses_same_requests_as_plain_chat(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(LLM, "_post", scripted_response),
            patch.object(LLM, "server_context", return_value=None),
        ):
            cfg = Config(vault=root)
            turns = [f"Give a brief reply number {i}." for i in range(32)]
            plain, _, _ = run_plain(cfg, turns, [], lambda _: None)
            agent = Agent(cfg, log=lambda _: None)
            with closing(agent.vault.db), patch.object(
                agent.vault, "prompt_context", side_effect=AssertionError("unexpected retrieval")
            ):
                for prompt in turns:
                    agent.ask(prompt)
                self.assertEqual(
                    [c["prompt_tokens"] for c in agent.llm.calls],
                    [c["prompt_tokens"] for c in plain.calls],
                )
                self.assertEqual(agent.vault._x("SELECT count(*) FROM chat_fts"), [(0,)])
                self.assertEqual(agent.context_report("How does memory work?")["mode"], "plain")
            print(f"32 casual brief turns | plain and fast path both "
                  f"{sum(c['prompt_tokens'] for c in plain.calls):,} estimated prompt tokens")

    def test_vault_override_does_not_leak_tool_messages_into_next_plain_turn(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(LLM, "server_context", return_value=None),
        ):
            requests = []

            def capture(llm, path, body):
                requests.append(body)
                return scripted_response(llm, path, body)

            with patch.object(LLM, "_post", capture):
                agent = Agent(Config(vault=root), log=lambda _: None)
                with closing(agent.vault.db):
                    agent.ask("/vault Remember my weather station uses SQLite.")
                    self.assertIn("tools", requests[0])
                    self.assertEqual(requests[0]["messages"][-1]["content"], "Remember my weather station uses SQLite.")
                    self.assertIsNotNone(agent.vault.get("Weather station"))
                    agent.ask("Give a brief reply.")
                    self.assertNotIn("tools", requests[-1])
                    self.assertFalse(any(
                        m["role"] == "tool" or m.get("tool_calls") for m in requests[-1]["messages"]
                    ))

    def test_compaction_and_tool_overhead_across_conversation_lengths(self):
        with tempfile.TemporaryDirectory() as root:
            mkdtemp = tempfile.mkdtemp
            vault_path = Path(root) / "vault"
            vault_path.mkdir()
            cfg = Config(vault=str(vault_path))
            with (
                patch.object(LLM, "_post", scripted_response),
                patch.object(LLM, "server_context", return_value=None),
                patch("qwen_vault.bench.tempfile.mkdtemp",
                      side_effect=lambda **kw: mkdtemp(dir=root, **kw)),
            ):
                for length, brief in ((4, False), (12, False), (32, False), (32, True)):
                    with self.subTest(turns=length, brief=brief):
                        prompt = "Give a brief reply" if brief else "Give a long explanation"
                        turns = ["Remember my weather station uses SQLite."] + [
                            f"{prompt} number {i}." for i in range(1, length)
                        ]
                        plain = summarise("plain", *run_plain(cfg, turns, [], lambda _: None), [])
                        llm, rows, answers, _, notes, stats = run_vault(
                            cfg, turns, [], lambda _: None, fresh_recall=False
                        )
                        vault = summarise("vault", llm, rows, answers, [])
                        results = compare(plain, vault)
                        reply_length = "brief" if brief else "long"
                        print(f"{length:2} turns ({reply_length:5}) | plain {plain['prompt_tokens_total']:6,} | "
                              f"vault {vault['prompt_tokens_total']:6,} | "
                              f"saved {results['prompt_tokens_saved']:+,} | "
                              f"first lead {results['first_turn_with_prompt_savings']} | "
                              f"requests {plain['requests']}/{vault['requests']}")
                        self.assertEqual(notes, ["Weather station.md"])
                        self.assertEqual(vault["requests_per_turn"][0], 2)
                        self.assertTrue(vault["estimated_tokens"])
                        if length == 4 or brief:
                            self.assertLess(results["prompt_tokens_saved"], 0)
                        if length == 32 and not brief:
                            self.assertEqual(vault["requests"], length + 1)
                            self.assertEqual(stats["notes"], 1)
                            self.assertGreater(results["prompt_tokens_saved"], 0)

    def test_evicted_chat_is_recalled_without_a_summary_request(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(LLM, "_post", scripted_response),
            patch.object(LLM, "server_context", return_value=None),
        ):
            cfg = Config(vault=root, history_budget_tokens=256)
            agent = Agent(cfg, log=lambda _: None)
            with closing(agent.vault.db):
                for prompt in ("Hi", "The terrarium is in the West alcove.",
                               "Give a long explanation.", "Give a brief reply."):
                    agent.ask(prompt)
                self.assertEqual(agent.ask("Where is the terrarium?"), "West alcove")
                self.assertEqual(len(agent.llm.calls), 5)
                self.assertFalse(any("terrarium is" in m["content"] for m in agent.history))
                passages = agent.vault._x("SELECT passage FROM chat_fts")
                self.assertTrue(any("West alcove" in p for (p,) in passages))
                self.assertFalse(any("Hello!" in p for (p,) in passages))
                fresh = Agent(cfg, vault=agent.vault, llm=agent.llm)
                self.assertEqual(fresh.ask("Where is the terrarium?"), "Unknown")

    def test_vector_retrieval_handles_different_wording_and_keyword_fallback(self):
        with tempfile.TemporaryDirectory() as root:
            agent = Agent(Config(vault=root, embed_model="fake-embedding"))
            with closing(agent.vault.db), patch.object(LLM, "embed", return_value=[[1.0, 0.0]]):
                vault = agent.vault
                vault.archive_turns(agent.conversation_id, ["Restaurant recommendation: Cinder Table."])
                vault.archive_turns("other-chat", ["Restaurant recommendation: private test passage."])
                _, excerpts = vault.prompt_context("Where should I dine?", agent.conversation_id, 400, 100)
                self.assertIn("Cinder Table", excerpts)
                self.assertNotIn("private test passage", excerpts)
                self.assertEqual(vault.prompt_context("Where should I dine?", agent.conversation_id, 400, 0)[1], "")
                with patch.object(LLM, "embed", side_effect=OSError("unavailable")):
                    _, excerpts = vault.prompt_context("Restaurant", agent.conversation_id, 400, 100)
                    self.assertIn("Cinder Table", excerpts)
