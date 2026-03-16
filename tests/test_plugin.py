"""Tests for the context_compressor package.

Run with:  python -m pytest tests/ -v
"""

from __future__ import annotations

import json
import unittest
from unittest.mock import MagicMock, patch

from context_compressor.cache import CompressionCache
from context_compressor.metrics import CompressionMetrics
from context_compressor.plugin import ContextCompressorPlugin


# ======================================================================
# Stage 1 - rule-based reducer (deterministic, no mocks needed)
# ======================================================================

class TestRuleBasedReduce(unittest.TestCase):
    """Stage 1 is pure string manipulation - easy to test exhaustively."""

    def setUp(self):
        self.plugin = ContextCompressorPlugin(verbose=False)

    def test_removes_urls(self):
        text = "Visit https://example.com for more info."
        result = self.plugin._rule_based_reduce(text)
        self.assertNotIn("https://", result)
        self.assertIn("Visit", result)

    def test_removes_citation_artefacts(self):
        text = "Some fact.\nWikipedia.org +7\nAnother fact."
        result = self.plugin._rule_based_reduce(text)
        self.assertNotIn("+7", result)
        self.assertIn("Some fact.", result)

    def test_deduplicates_lines(self):
        text = "Line A\nLine B\nLine A\nLine C\nLine B"
        result = self.plugin._rule_based_reduce(text)
        self.assertEqual(result.count("Line A"), 1)
        self.assertEqual(result.count("Line B"), 1)
        self.assertEqual(result.count("Line C"), 1)

    def test_collapses_whitespace(self):
        text = "Hello\n\n\n\n\nWorld"
        result = self.plugin._rule_based_reduce(text)
        self.assertNotIn("\n\n\n", result)
        self.assertIn("Hello", result)
        self.assertIn("World", result)

    def test_collapses_multiple_spaces(self):
        text = "Hello    World"
        result = self.plugin._rule_based_reduce(text)
        self.assertNotIn("    ", result)
        self.assertIn("Hello World", result)

    def test_removes_repeated_dots(self):
        text = "Wait... what?"
        result = self.plugin._rule_based_reduce(text)
        self.assertNotIn("...", result)
        self.assertIn("Wait. what?", result)

    def test_empty_input(self):
        result = self.plugin._rule_based_reduce("")
        self.assertEqual(result, "")

    def test_preserves_meaningful_content(self):
        text = "The quick brown fox jumps over the lazy dog."
        result = self.plugin._rule_based_reduce(text)
        self.assertEqual(result, text)


# ======================================================================
# CompressionMetrics
# ======================================================================

class TestCompressionMetrics(unittest.TestCase):

    def test_token_reduction_pct(self):
        m = CompressionMetrics(original_tokens=1000, final_tokens=200)
        self.assertAlmostEqual(m.token_reduction_pct, 80.0)

    def test_char_reduction_pct(self):
        m = CompressionMetrics(original_chars=5000, compressed_chars=1000)
        self.assertAlmostEqual(m.char_reduction_pct, 80.0)

    def test_zero_original_tokens(self):
        m = CompressionMetrics(original_tokens=0, final_tokens=0)
        self.assertEqual(m.token_reduction_pct, 0.0)

    def test_summary_string(self):
        m = CompressionMetrics(
            original_tokens=1000, final_tokens=200,
            stage1_applied=True, stage1_tokens=600,
            stage2_applied=True, stage2_tokens=200,
            compressor_latency_ms=150.0,
        )
        s = m.summary()
        self.assertIn("1000", s)
        self.assertIn("200", s)
        self.assertIn("80%", s)

    def test_summary_with_tools(self):
        m = CompressionMetrics(
            original_tokens=1000, final_tokens=200,
            stage1_applied=True, stage1_tokens=600,
            tools_original=5, tools_selected=2,
        )
        s = m.summary()
        self.assertIn("tools: 5", s)
        self.assertIn("2", s)

    def test_tools_fields_default(self):
        m = CompressionMetrics()
        self.assertEqual(m.tools_original, 0)
        self.assertEqual(m.tools_selected, 0)


# ======================================================================
# CompressionCache
# ======================================================================

class TestCompressionCache(unittest.TestCase):

    def test_put_and_get(self):
        cache = CompressionCache(max_size=10, ttl_seconds=60)
        key = CompressionCache.make_key("doc", "query")
        cache.put(key, "compressed result")
        self.assertEqual(cache.get(key), "compressed result")

    def test_miss_returns_none(self):
        cache = CompressionCache(max_size=10)
        self.assertIsNone(cache.get("nonexistent"))

    def test_eviction_on_max_size(self):
        cache = CompressionCache(max_size=2, ttl_seconds=0)
        cache.put("k1", "v1")
        cache.put("k2", "v2")
        cache.put("k3", "v3")  # should evict k1
        self.assertIsNone(cache.get("k1"))
        self.assertEqual(cache.get("k2"), "v2")
        self.assertEqual(cache.get("k3"), "v3")

    def test_clear(self):
        cache = CompressionCache(max_size=10)
        cache.put("a", "b")
        cache.clear()
        self.assertEqual(cache.size, 0)

    def test_deterministic_key(self):
        k1 = CompressionCache.make_key("doc", "query")
        k2 = CompressionCache.make_key("doc", "query")
        k3 = CompressionCache.make_key("doc", "different query")
        self.assertEqual(k1, k2)
        self.assertNotEqual(k1, k3)


# ======================================================================
# Plugin - compress() API (mocked LLM calls)
# ======================================================================

class TestPluginCompress(unittest.TestCase):

    def _make_mock_response(self, content="Mocked response"):
        mock_resp = MagicMock()
        mock_resp.choices = [MagicMock()]
        mock_resp.choices[0].message.content = content
        return mock_resp

    @patch("context_compressor.plugin.litellm")
    def test_below_threshold_no_compression(self, mock_litellm):
        """When under threshold, messages and tools pass through unmodified."""
        mock_litellm.token_counter.side_effect = Exception("no tokenizer")

        plugin = ContextCompressorPlugin(
            compression_threshold=9999, verbose=False,
        )
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello!"},
        ]
        result = plugin.compress(messages=messages)

        # Messages should be unmodified
        self.assertEqual(result["messages"], messages)
        self.assertIsNone(result["tools"])

        # Metrics should show no compression
        m = result["metrics"]
        self.assertFalse(m.stage1_applied)
        self.assertFalse(m.stage2_applied)

    @patch("context_compressor.plugin.litellm")
    def test_below_threshold_tools_pass_through(self, mock_litellm):
        """When under threshold, tools pass through unmodified."""
        mock_litellm.token_counter.side_effect = Exception("no tokenizer")

        plugin = ContextCompressorPlugin(
            compression_threshold=9999, verbose=False,
        )
        messages = [
            {"role": "user", "content": "Hello!"},
        ]
        tools = [{"type": "function", "function": {"name": "test_tool", "description": "A test"}}]
        result = plugin.compress(messages=messages, tools=tools)

        self.assertEqual(result["tools"], tools)
        self.assertEqual(result["metrics"].tools_original, 1)
        self.assertEqual(result["metrics"].tools_selected, 1)

    @patch("context_compressor.plugin.litellm")
    def test_above_threshold_triggers_compression(self, mock_litellm):
        """When over threshold, compression pipeline fires."""
        mock_litellm.token_counter.side_effect = Exception("no tokenizer")
        mock_litellm.completion.return_value = self._make_mock_response("extracted sentence")

        plugin = ContextCompressorPlugin(
            compression_threshold=10, verbose=False, chars_per_token=4.0,
        )
        long_doc = "Word " * 200
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": f"Doc:\n\n{long_doc}\n\nWhat is it?"},
        ]
        result = plugin.compress(messages=messages)

        # Should have called completion for the compressor
        mock_litellm.completion.assert_called()
        self.assertTrue(result["metrics"].stage1_applied)

    @patch("context_compressor.plugin.litellm")
    def test_compress_with_tools_selects_relevant(self, mock_litellm):
        """When tools provided, Stage 3 selects relevant tools."""
        call_count = [0]

        def completion_side_effect(*args, **kwargs):
            call_count[0] += 1
            messages = kwargs.get("messages", [])
            # Check if this is the tool selector call
            if any("tool selector" in m.get("content", "").lower() for m in messages):
                return self._make_mock_response('["calculator"]')
            return self._make_mock_response("extracted sentence")

        mock_litellm.token_counter.side_effect = Exception("no tokenizer")
        mock_litellm.completion.side_effect = completion_side_effect

        plugin = ContextCompressorPlugin(
            compression_threshold=10, verbose=False,
        )
        long_doc = "Word " * 200
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": f"Doc:\n\n{long_doc}\n\nWhat is 2+2?"},
        ]
        tools = [
            {"type": "function", "function": {"name": "calculator", "description": "Math"}},
            {"type": "function", "function": {"name": "search_web", "description": "Search"}},
            {"type": "function", "function": {"name": "get_weather", "description": "Weather"}},
        ]
        result = plugin.compress(messages=messages, tools=tools)

        # Should have selected only calculator
        self.assertEqual(len(result["tools"]), 1)
        self.assertEqual(result["tools"][0]["function"]["name"], "calculator")
        self.assertEqual(result["metrics"].tools_original, 3)
        self.assertEqual(result["metrics"].tools_selected, 1)

    @patch("context_compressor.plugin.litellm")
    def test_compress_with_tools_none_needed(self, mock_litellm):
        """When SLM returns empty list, no tools are selected (valid answer)."""
        def completion_side_effect(*args, **kwargs):
            messages = kwargs.get("messages", [])
            if any("tool selector" in m.get("content", "").lower() for m in messages):
                return self._make_mock_response('[]')
            return self._make_mock_response("extracted sentence")

        mock_litellm.token_counter.side_effect = Exception("no tokenizer")
        mock_litellm.completion.side_effect = completion_side_effect

        plugin = ContextCompressorPlugin(
            compression_threshold=10, verbose=False,
        )
        long_doc = "Word " * 200
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": f"Doc:\n\n{long_doc}\n\nWhat is it?"},
        ]
        tools = [
            {"type": "function", "function": {"name": "search_web", "description": "Search"}},
            {"type": "function", "function": {"name": "calculator", "description": "Math"}},
        ]
        result = plugin.compress(messages=messages, tools=tools)

        # No tools needed — empty list is correct
        self.assertEqual(result["tools"], [])
        self.assertEqual(result["metrics"].tools_original, 2)
        self.assertEqual(result["metrics"].tools_selected, 0)

    @patch("context_compressor.plugin.litellm")
    def test_tool_selector_fallback_keeps_all(self, mock_litellm):
        """If tool selector fails, all tools are kept."""
        call_count = [0]

        def completion_side_effect(*args, **kwargs):
            call_count[0] += 1
            messages = kwargs.get("messages", [])
            if any("tool selector" in m.get("content", "").lower() for m in messages):
                raise RuntimeError("Tool selector down")
            return self._make_mock_response("extracted sentence")

        mock_litellm.token_counter.side_effect = Exception("no tokenizer")
        mock_litellm.completion.side_effect = completion_side_effect

        plugin = ContextCompressorPlugin(
            compression_threshold=10, verbose=False,
        )
        long_doc = "Word " * 200
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": f"Doc:\n\n{long_doc}\n\nWhat is it?"},
        ]
        tools = [
            {"type": "function", "function": {"name": "tool1", "description": "T1"}},
            {"type": "function", "function": {"name": "tool2", "description": "T2"}},
        ]
        result = plugin.compress(messages=messages, tools=tools)

        # All tools should be kept on failure
        self.assertEqual(len(result["tools"]), 2)

    @patch("context_compressor.plugin.litellm")
    def test_compressor_failure_graceful_fallback(self, mock_litellm):
        """If the compressor LLM call fails, Stage 1 output is used."""
        mock_litellm.token_counter.side_effect = Exception("no tokenizer")
        mock_litellm.completion.side_effect = RuntimeError("API down")

        plugin = ContextCompressorPlugin(
            compression_threshold=10, verbose=False,
        )
        long_doc = "Sentence. " * 200
        messages = [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": f"Doc:\n\n{long_doc}\n\nSummarise."},
        ]
        # Should not raise - falls back gracefully
        result = plugin.compress(messages=messages)
        self.assertIn("messages", result)
        self.assertIn("metrics", result)

    @patch("context_compressor.plugin.litellm")
    def test_cache_hit_skips_compressor(self, mock_litellm):
        """Second call with same content should hit cache."""
        mock_litellm.token_counter.side_effect = Exception("no tokenizer")
        mock_litellm.completion.return_value = self._make_mock_response("extracted")

        plugin = ContextCompressorPlugin(
            compression_threshold=10, verbose=False,
        )
        long_doc = "Important fact. " * 200
        messages = [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": f"Doc:\n\n{long_doc}\n\nWhat fact?"},
        ]

        # First call: compressor fires
        plugin.compress(messages=messages)
        first_call_count = mock_litellm.completion.call_count

        # Second call: cache hit - compressor should NOT fire again
        plugin.compress(messages=messages)
        self.assertEqual(mock_litellm.completion.call_count, first_call_count)
        self.assertEqual(plugin._total_cache_hits, 1)

    @patch("context_compressor.plugin.litellm")
    def test_stats_accumulate(self, mock_litellm):
        """stats() should accumulate across multiple calls."""
        mock_litellm.token_counter.side_effect = Exception("no tokenizer")

        plugin = ContextCompressorPlugin(
            compression_threshold=9999, verbose=False,
        )
        messages = [
            {"role": "system", "content": "Hi."},
            {"role": "user", "content": "Hello!"},
        ]
        plugin.compress(messages=messages)
        plugin.compress(messages=messages)

        s = plugin.stats()
        self.assertEqual(s["total_requests"], 2)

    @patch("context_compressor.plugin.litellm")
    def test_compress_returns_correct_structure(self, mock_litellm):
        """compress() should return dict with messages, tools, metrics."""
        mock_litellm.token_counter.side_effect = Exception("no tokenizer")

        plugin = ContextCompressorPlugin(
            compression_threshold=9999, verbose=False,
        )
        messages = [{"role": "user", "content": "Hi!"}]
        result = plugin.compress(messages=messages)

        self.assertIn("messages", result)
        self.assertIn("tools", result)
        self.assertIn("metrics", result)
        self.assertIsInstance(result["metrics"], CompressionMetrics)


# ======================================================================
# Plugin - backward-compatible chat_completion() (mocked LLM calls)
# ======================================================================

class TestPluginChatCompletion(unittest.TestCase):

    def _make_mock_response(self, content="Mocked response"):
        mock_resp = MagicMock()
        mock_resp.choices = [MagicMock()]
        mock_resp.choices[0].message.content = content
        return mock_resp

    @patch("context_compressor.plugin.litellm")
    def test_chat_completion_below_threshold(self, mock_litellm):
        """chat_completion under threshold passes messages through and calls LLM."""
        mock_litellm.token_counter.side_effect = Exception("no tokenizer")
        mock_litellm.completion.return_value = self._make_mock_response()

        plugin = ContextCompressorPlugin(
            compression_threshold=9999, verbose=False,
        )
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello!"},
        ]
        plugin.chat_completion(model="groq/llama-3.1-8b-instant", messages=messages)

        # Should call completion once (main model only)
        mock_litellm.completion.assert_called_once()
        call_kwargs = mock_litellm.completion.call_args
        self.assertEqual(call_kwargs.kwargs["messages"], messages)

    @patch("context_compressor.plugin.litellm")
    def test_chat_completion_above_threshold(self, mock_litellm):
        """chat_completion over threshold compresses then calls LLM."""
        mock_litellm.token_counter.side_effect = Exception("no tokenizer")
        mock_litellm.completion.return_value = self._make_mock_response("extracted sentence")

        plugin = ContextCompressorPlugin(
            compression_threshold=10, verbose=False, chars_per_token=4.0,
        )
        long_doc = "Word " * 200
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": f"Doc:\n\n{long_doc}\n\nWhat is it?"},
        ]
        plugin.chat_completion(model="groq/llama-3.1-8b-instant", messages=messages)

        # Should call completion at least twice: compressor + main
        self.assertGreaterEqual(mock_litellm.completion.call_count, 2)
        self.assertTrue(plugin.last_metrics.stage1_applied)

    @patch("context_compressor.plugin.litellm")
    def test_streaming_passthrough(self, mock_litellm):
        """stream=True is passed through to litellm.completion."""
        mock_litellm.token_counter.side_effect = Exception("no tokenizer")
        mock_litellm.completion.return_value = iter(["chunk1", "chunk2"])

        plugin = ContextCompressorPlugin(
            compression_threshold=9999, verbose=False,
        )
        messages = [
            {"role": "user", "content": "Hi!"},
        ]
        plugin.chat_completion(model="test", messages=messages, stream=True)

        call_kwargs = mock_litellm.completion.call_args
        self.assertTrue(call_kwargs.kwargs.get("stream"))


if __name__ == "__main__":
    unittest.main()
