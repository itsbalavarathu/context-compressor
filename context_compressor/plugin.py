"""Core ContextCompressorPlugin implementation.

Three-stage compression pipeline:
    Stage 1 -- Rule-based cleanup (free): URLs, duplicates, whitespace.
    Stage 2 -- SLM extractive compression (word-for-word, no hallucination).
    Stage 3 -- SLM tool selection (prune irrelevant tools).
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Optional

import litellm

from context_compressor.cache import CompressionCache
from context_compressor.metrics import CompressionMetrics

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Extractive-only system prompt for the SLM compressor
# ---------------------------------------------------------------------------
_EXTRACTOR_SYSTEM_PROMPT = """\
You are a sentence extractor, not a summarizer.
Given a document and a question, your ONLY job is to copy the sentences \
from the document that are directly relevant to the question - WORD FOR WORD.

STRICT RULES:
- Copy sentences EXACTLY as they appear in the document.
- Do NOT rephrase, rewrite, or summarise anything.
- Do NOT add any word that is not already in the document.
- Do NOT add conclusions, commentary, or elaboration.
- Output ONLY the extracted sentences, one per line.
- If nothing is relevant, output exactly: [NOT FOUND]
"""

# ---------------------------------------------------------------------------
# Tool-selector system prompt for the SLM
# ---------------------------------------------------------------------------
_TOOL_SELECTOR_SYSTEM_PROMPT = """\
You are a tool selector. Given a user question and a list of available tools, \
your ONLY job is to return the names of tools that are relevant to answering \
the question.

STRICT RULES:
- Return ONLY a JSON array of tool names, e.g. ["search", "calculator"]
- Do NOT add explanation, commentary, or reasoning.
- If NO tools are relevant, return exactly: []
- Do NOT invent tool names - only use names from the provided list.
"""


class ContextCompressorPlugin:
    """Two-stage context-compression + tool-selection engine.

    The primary API is :meth:`compress` - it takes messages and optional
    tool definitions, runs the compression pipeline, and returns a dict
    with ``messages``, ``tools``, and ``metrics``.

    For convenience, :meth:`chat_completion` and :meth:`achat_completion`
    are also available - they call ``compress()`` internally and then
    forward to ``litellm.completion`` / ``litellm.acompletion``.

    Parameters
    ----------
    compressor_model : str
        A cheap/fast model string understood by ``litellm`` used for the
        Stage-2 extractive compression (e.g. ``"groq/llama-3.1-8b-instant"``).
    compression_threshold : int
        Estimated token count above which compression is triggered.
    max_summary_tokens : int
        Maximum tokens the compressor model may generate.
    chars_per_token : float
        Rough character-to-token ratio used as fallback when ``litellm``'s
        token counter is unavailable for the chosen model.
    cache_max_size : int
        Maximum entries in the compression cache (0 disables caching).
    cache_ttl : float
        Time-to-live in seconds for each cache entry.
    verbose : bool
        When ``True`` (the default), print progress to stdout.  Set to
        ``False`` for library / production use where only logging is wanted.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        compressor_model: str = "groq/llama-3.1-8b-instant",
        compression_threshold: int = 3000,
        max_summary_tokens: int = 500,
        chars_per_token: float = 4.0,
        cache_max_size: int = 256,
        cache_ttl: float = 600.0,
        verbose: bool = True,
    ) -> None:
        self.compressor_model = compressor_model
        self.threshold = compression_threshold
        self.max_summary_tokens = max_summary_tokens
        self.chars_per_token = chars_per_token
        self.verbose = verbose

        # Compression cache
        self._cache: Optional[CompressionCache] = None
        if cache_max_size > 0:
            self._cache = CompressionCache(
                max_size=cache_max_size, ttl_seconds=cache_ttl,
            )

        # Metrics for the most recent call
        self.last_metrics: Optional[CompressionMetrics] = None

        # Cumulative session stats
        self._total_requests: int = 0
        self._total_compressed: int = 0
        self._total_original_tokens: int = 0
        self._total_final_tokens: int = 0
        self._total_cache_hits: int = 0

        logger.info("Compressor model: %s", compressor_model)
        self._print(f"Compressor model: {compressor_model}")

    # ------------------------------------------------------------------
    # Helpers - output
    # ------------------------------------------------------------------

    def _print(self, msg: str) -> None:
        """Print only when verbose mode is enabled."""
        if self.verbose:
            print(msg)

    # ------------------------------------------------------------------
    # Token estimator (accurate with fallback)
    # ------------------------------------------------------------------

    def _estimate_tokens(self, messages: list[dict[str, str]], model: str | None = None) -> int:
        """Estimate token count - uses litellm's counter when possible."""
        target = model or self.compressor_model
        try:
            return litellm.token_counter(model=target, messages=messages)
        except Exception:
            total_chars = sum(len(m.get("content", "")) for m in messages)
            return int(total_chars / self.chars_per_token)

    def _estimate_tokens_text(self, text: str, model: str | None = None) -> int:
        """Estimate token count for a plain text string."""
        return self._estimate_tokens(
            [{"role": "user", "content": text}], model=model,
        )

    def _estimate_tools_tokens(self, tools: list[dict] | None) -> int:
        """Estimate token count for tool definitions."""
        if not tools:
            return 0
        tools_json = json.dumps(tools)
        return self._estimate_tokens_text(tools_json)

    # ------------------------------------------------------------------
    # Stage 1 - Rule-based pre-processor (free, deterministic)
    # ------------------------------------------------------------------

    def _rule_based_reduce(self, text: str) -> str:
        """Clean and deduplicate *text* without using any LLM.

        Handles both structured (JSON, CSV, tables) and unstructured documents.
        """
        # Remove hyperlinks
        text = re.sub(r"https?://\S+", "", text)

        # Remove source-citation artefacts like "Ireland.ie +2" or "Wikipedia +7"
        text = re.sub(r"\b[\w.]+\.[a-z]{2,}\s*\+\d+", "", text, flags=re.IGNORECASE)

        # Collapse runs of whitespace / blank lines
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r" {2,}", " ", text)

        # Remove repeated punctuation
        text = re.sub(r"[.]{2,}", ".", text)

        # Deduplicate repeated lines (common when documents are repeated
        # in the prompt for emphasis or by mistake)
        seen: set[str] = set()
        deduped_lines: list[str] = []
        for line in text.splitlines():
            normalised = line.strip()
            if normalised and normalised not in seen:
                seen.add(normalised)
                deduped_lines.append(line)
        text = "\n".join(deduped_lines)

        return text.strip()

    # ------------------------------------------------------------------
    # Stage 2 - SLM extractive compressor (with error handling + cache)
    # ------------------------------------------------------------------

    def _extractive_compress(self, raw_context: str, query: str) -> tuple[str, float]:
        """Extract relevant sentences via the cheap SLM.

        Returns
        -------
        tuple[str, float]
            (compressed_text, latency_ms)
        """
        # Check cache first
        cache_key: str | None = None
        if self._cache is not None:
            cache_key = CompressionCache.make_key(raw_context, query)
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._total_cache_hits += 1
                self._print("Cache hit - reusing previous compression.")
                logger.info("Compression cache hit (key=%s...)", cache_key[:12])
                return cached, 0.0

        t0 = time.perf_counter()
        try:
            response = litellm.completion(
                model=self.compressor_model,
                messages=[
                    {"role": "system", "content": _EXTRACTOR_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"Document:\n{raw_context}\n\n"
                            f"Question:\n{query}\n\n"
                            "Extract only the relevant sentences, word for word."
                        ),
                    },
                ],
                max_tokens=self.max_summary_tokens,
            )
            compressed = response.choices[0].message.content.strip()
        except Exception as exc:
            # Graceful fallback: return the Stage-1 output unmodified
            logger.warning(
                "Stage 2 compressor failed (%s: %s). Falling back to Stage 1 output.",
                type(exc).__name__, exc,
            )
            self._print(f"Warning: Compressor error: {exc}. Falling back to Stage 1 output.")
            return raw_context, 0.0

        latency_ms = (time.perf_counter() - t0) * 1000

        # Store in cache
        if self._cache is not None and cache_key is not None:
            self._cache.put(cache_key, compressed)

        logger.info(
            "Compressed %d chars -> %d chars (%.0f%% reduction) in %.0f ms",
            len(raw_context), len(compressed),
            (1 - len(compressed) / max(len(raw_context), 1)) * 100,
            latency_ms,
        )
        self._print(
            f"Compressed {len(raw_context)} chars -> {len(compressed)} chars "
            f"({(1 - len(compressed) / max(len(raw_context), 1)) * 100:.0f}% reduction)"
        )
        return compressed, latency_ms

    # ------------------------------------------------------------------
    # Async Stage 2
    # ------------------------------------------------------------------

    async def _aextractive_compress(self, raw_context: str, query: str) -> tuple[str, float]:
        """Async version of ``_extractive_compress``."""
        cache_key: str | None = None
        if self._cache is not None:
            cache_key = CompressionCache.make_key(raw_context, query)
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._total_cache_hits += 1
                self._print("Cache hit - reusing previous compression.")
                return cached, 0.0

        t0 = time.perf_counter()
        try:
            response = await litellm.acompletion(
                model=self.compressor_model,
                messages=[
                    {"role": "system", "content": _EXTRACTOR_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"Document:\n{raw_context}\n\n"
                            f"Question:\n{query}\n\n"
                            "Extract only the relevant sentences, word for word."
                        ),
                    },
                ],
                max_tokens=self.max_summary_tokens,
            )
            compressed = response.choices[0].message.content.strip()
        except Exception as exc:
            logger.warning(
                "Stage 2 compressor failed (%s: %s). Falling back to Stage 1 output.",
                type(exc).__name__, exc,
            )
            self._print(f"Warning: Compressor error: {exc}. Falling back to Stage 1 output.")
            return raw_context, 0.0

        latency_ms = (time.perf_counter() - t0) * 1000

        if self._cache is not None and cache_key is not None:
            self._cache.put(cache_key, compressed)

        self._print(
            f"Compressed {len(raw_context)} chars -> {len(compressed)} chars "
            f"({(1 - len(compressed) / max(len(raw_context), 1)) * 100:.0f}% reduction)"
        )
        return compressed, latency_ms

    # ------------------------------------------------------------------
    # Stage 3 - Tool selector (SLM-based, only when tools provided)
    # ------------------------------------------------------------------

    def _select_tools(self, query: str, tools: list[dict]) -> tuple[list[dict], float]:
        """Select only the tools relevant to the user query.

        Returns (selected_tools, latency_ms).
        """
        if not tools:
            return tools, 0.0

        # Build a compact description list for the SLM
        tools_description = json.dumps(
            [
                {
                    "name": t.get("function", {}).get("name", t.get("name", "unknown")),
                    "description": t.get("function", {}).get(
                        "description", t.get("description", ""),
                    ),
                }
                for t in tools
            ],
            indent=2,
        )

        t0 = time.perf_counter()
        try:
            response = litellm.completion(
                model=self.compressor_model,
                messages=[
                    {"role": "system", "content": _TOOL_SELECTOR_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"User question:\n{query}\n\n"
                            f"Available tools:\n{tools_description}\n\n"
                            "Return ONLY a JSON array of relevant tool names."
                        ),
                    },
                ],
                max_tokens=200,
            )
            raw_output = response.choices[0].message.content.strip()

            # Parse the JSON array from the response
            selected_names = json.loads(raw_output)
            if not isinstance(selected_names, list):
                selected_names = [
                    t.get("function", {}).get("name", t.get("name"))
                    for t in tools
                ]
        except Exception as exc:
            logger.warning(
                "Tool selector failed (%s: %s). Keeping all tools.",
                type(exc).__name__, exc,
            )
            self._print(f"Warning: Tool selector error: {exc}. Keeping all tools.")
            return tools, 0.0

        latency_ms = (time.perf_counter() - t0) * 1000

        # Filter tools by selected names
        selected_tools = [
            t for t in tools
            if t.get("function", {}).get("name", t.get("name", "unknown")) in selected_names
        ]

        # Empty list is a valid answer (no tools needed for this query)
        if not selected_tools:
            self._print("No tools needed for this query.")
            return [], latency_ms

        self._print(
            f"Tools: {len(tools)} -> {len(selected_tools)} "
            f"(selected: {[t.get('function', {}).get('name', t.get('name')) for t in selected_tools]})"
        )
        return selected_tools, latency_ms

    # ------------------------------------------------------------------
    # Core compression pipeline (shared by sync + async)
    # ------------------------------------------------------------------

    def _build_compression_inputs(
        self, messages: list[dict[str, str]], model: str | None = None,
    ) -> tuple[str, str, str, int, int]:
        """Parse messages and run Stage 1.

        Returns (raw_context, stage1_context, query, estimated_tokens, stage1_tokens).
        """
        estimated_tokens = self._estimate_tokens(messages, model)
        self._print(f"Estimated token count: {estimated_tokens} tokens")

        # Split last user message: bulk body vs. trailing question
        latest_content = messages[-1].get("content", "")
        split_idx = latest_content.rfind("\n\n")
        if split_idx != -1:
            body = latest_content[:split_idx]
            query = latest_content[split_idx:].strip()
        else:
            body = ""
            query = latest_content

        # Build raw context blob from history + document body
        history_parts = [
            f"{m['role']}: {m.get('content', '')}" for m in messages[:-1]
        ]
        if body:
            history_parts.append(f"user: {body}")
        raw_context = "\n".join(history_parts)

        # Stage 1: rule-based
        stage1_context = self._rule_based_reduce(raw_context)
        stage1_messages = [
            {"role": "system", "content": stage1_context},
            {"role": "user", "content": query},
        ]
        stage1_tokens = self._estimate_tokens(stage1_messages, model)
        self._print(f"After Stage 1 (rule-based): {stage1_tokens} est. tokens")

        return raw_context, stage1_context, query, estimated_tokens, stage1_tokens

    def _build_optimized_messages(
        self, final_context: str, query: str, system_msg: Optional[str] = None,
    ) -> list[dict[str, str]]:
        optimized = []
        if system_msg:
            optimized.append({"role": "system", "content": system_msg})

        optimized.append(
            {
                "role": "system",
                "content": f"Conversation context (compressed):\n{final_context}",
            }
        )
        optimized.append({"role": "user", "content": query})
        return optimized

    def _record_metrics(
        self,
        original_tokens: int,
        stage1_tokens: int,
        stage2_tokens: Optional[int],
        final_tokens: int,
        stage1_applied: bool,
        stage2_applied: bool,
        compressor_latency_ms: float,
        original_chars: int,
        compressed_chars: int,
        tools_original: int = 0,
        tools_selected: int = 0,
    ) -> CompressionMetrics:
        metrics = CompressionMetrics(
            original_tokens=original_tokens,
            stage1_tokens=stage1_tokens,
            stage2_tokens=stage2_tokens,
            final_tokens=final_tokens,
            compression_ratio=final_tokens / max(original_tokens, 1),
            stage1_applied=stage1_applied,
            stage2_applied=stage2_applied,
            compressor_latency_ms=compressor_latency_ms,
            original_chars=original_chars,
            compressed_chars=compressed_chars,
            tools_original=tools_original,
            tools_selected=tools_selected,
        )
        self.last_metrics = metrics

        # Update cumulative stats
        self._total_requests += 1
        if stage1_applied or stage2_applied:
            self._total_compressed += 1
        self._total_original_tokens += original_tokens
        self._total_final_tokens += final_tokens

        self._print(
            f"Tokens: {original_tokens} -> {final_tokens} "
            f"({metrics.token_reduction_pct:.0f}% token reduction)"
        )
        return metrics

    # ------------------------------------------------------------------
    # Public API - compress() (primary API)
    # ------------------------------------------------------------------

    def compress(
        self,
        messages: list[dict[str, str]],
        tools: list[dict] | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Compress messages and optionally select relevant tools.

        This is the **primary API**.  It runs the full compression pipeline
        and returns the optimised payload.  The caller is responsible for
        sending the result to the main LLM and handling tool execution.

        Parameters
        ----------
        messages : list[dict]
            Standard chat messages (system, user, assistant roles).
        tools : list[dict] | None
            Optional list of tool definitions in OpenAI format.
        model : str | None
            Optional model name for accurate token counting.

        Returns
        -------
        dict with keys:
            - ``messages``: compressed message list
            - ``tools``: filtered tool list (or ``None`` if no tools provided)
            - ``metrics``: :class:`CompressionMetrics` for this call
        """
        # ── Check compress-level cache ──────────────────────────
        compress_cache_key: str | None = None
        if self._cache is not None:
            # Build a deterministic key from full input
            msg_blob = json.dumps(messages, sort_keys=True, ensure_ascii=False)
            tools_blob = json.dumps(tools, sort_keys=True, ensure_ascii=False) if tools else ""
            compress_cache_key = CompressionCache.make_key(msg_blob, tools_blob)
            cached_result = self._cache.get(compress_cache_key)
            if cached_result is not None:
                self._total_cache_hits += 1
                self._print("Cache hit - reusing previous compression result.")
                # Re-record metrics so session stats stay accurate
                metrics = cached_result["metrics"]
                self._total_requests += 1
                self._total_original_tokens += metrics.original_tokens
                self._total_final_tokens += metrics.final_tokens
                if metrics.stage1_applied or metrics.stage2_applied:
                    self._total_compressed += 1
                # Return with latency zeroed to reflect cache hit
                from dataclasses import replace as _dc_replace
                cached_metrics = _dc_replace(metrics, compressor_latency_ms=0.0)
                return {
                    "messages": cached_result["messages"],
                    "tools": cached_result["tools"],
                    "metrics": cached_metrics,
                }

        tools_tokens = self._estimate_tools_tokens(tools)
        estimated_tokens = self._estimate_tokens(messages, model)
        total_estimated = estimated_tokens + tools_tokens

        if total_estimated > self.threshold and len(messages) > 1:
            self._print(
                f"Threshold exceeded ({total_estimated} est. tokens, "
                f"messages: {estimated_tokens}, tools: {tools_tokens}). "
                "Triggering compression..."
            )

            raw_context, stage1_context, query, est_tok, s1_tok = \
                self._build_compression_inputs(messages, model)

            # Stage 2 if still needed
            stage2_tokens: Optional[int] = None
            compressor_latency = 0.0
            if s1_tok + tools_tokens > self.threshold:
                self._print("Still above threshold. Triggering Stage 2 (SLM extraction)...")
                final_context, compressor_latency = self._extractive_compress(
                    stage1_context, query,
                )
            else:
                self._print("Stage 1 sufficient. Skipping SLM compressor.")
                final_context = stage1_context

            # Extract original system message to preserve instructions
            system_msg = None
            if messages and messages[0].get("role") == "system":
                system_msg = messages[0].get("content")

            optimized_messages = self._build_optimized_messages(
                final_context, query, system_msg=system_msg,
            )
            final_msg_tokens = self._estimate_tokens(optimized_messages, model)

            if s1_tok + tools_tokens > self.threshold:
                stage2_tokens = final_msg_tokens

            # Stage 3: tool selection
            selected_tools = tools
            tool_latency = 0.0
            tools_original = len(tools) if tools else 0
            tools_selected = tools_original
            if tools:
                selected_tools, tool_latency = self._select_tools(query, tools)
                tools_selected = len(selected_tools) if selected_tools else 0

            final_tools_tokens = self._estimate_tools_tokens(selected_tools)
            final_total = final_msg_tokens + final_tools_tokens

            metrics = self._record_metrics(
                original_tokens=est_tok + tools_tokens,
                stage1_tokens=s1_tok,
                stage2_tokens=stage2_tokens,
                final_tokens=final_total,
                stage1_applied=True,
                stage2_applied=s1_tok + tools_tokens > self.threshold,
                compressor_latency_ms=compressor_latency + tool_latency,
                original_chars=len(raw_context),
                compressed_chars=len(final_context),
                tools_original=tools_original,
                tools_selected=tools_selected,
            )

            result = {
                "messages": optimized_messages,
                "tools": selected_tools if tools else None,
                "metrics": metrics,
            }
            if self._cache is not None and compress_cache_key is not None:
                self._cache.put(compress_cache_key, result)
            return result
        else:
            # No compression needed
            tools_original = len(tools) if tools else 0
            metrics = self._record_metrics(
                original_tokens=total_estimated,
                stage1_tokens=total_estimated,
                stage2_tokens=None,
                final_tokens=total_estimated,
                stage1_applied=False,
                stage2_applied=False,
                compressor_latency_ms=0.0,
                original_chars=0,
                compressed_chars=0,
                tools_original=tools_original,
                tools_selected=tools_original,
            )
            result = {
                "messages": messages,
                "tools": tools,
                "metrics": metrics,
            }
            if self._cache is not None and compress_cache_key is not None:
                self._cache.put(compress_cache_key, result)
            return result

    # ------------------------------------------------------------------
    # Public API - async compress()
    # ------------------------------------------------------------------

    async def acompress(
        self,
        messages: list[dict[str, str]],
        tools: list[dict] | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Async version of :meth:`compress`.

        Uses ``litellm.acompletion`` for Stage 2.  Same interface.
        """
        import asyncio
        return await asyncio.to_thread(self.compress, messages, tools, model)

    # ------------------------------------------------------------------
    # Backward-compatible convenience - chat_completion (sync)
    # ------------------------------------------------------------------

    def chat_completion(
        self,
        model: str,
        messages: list[dict[str, str]],
        tools: list[dict] | None = None,
        stream: bool = False,
        **kwargs: Any,
    ):
        """Convenience method: compress + forward to LLM.

        Calls :meth:`compress` internally, then forwards the compressed
        payload to ``litellm.completion``.  Kept for backward compatibility.

        Parameters
        ----------
        model : str
            Target model string (e.g. ``"gpt-4o"``).
        messages : list[dict]
            Standard OpenAI-style message list.
        tools : list[dict] | None
            Optional tool definitions in OpenAI format.
        stream : bool
            Pass ``True`` to receive a streaming response iterator.
        **kwargs
            Extra keyword arguments forwarded to ``litellm.completion``.
        """
        result = self.compress(messages=messages, tools=tools, model=model)

        llm_kwargs: dict[str, Any] = {
            "model": model,
            "messages": result["messages"],
            "stream": stream,
            **kwargs,
        }
        if result["tools"]:
            llm_kwargs["tools"] = result["tools"]

        self._print("Forwarding to main LLM...")
        return litellm.completion(**llm_kwargs)

    # ------------------------------------------------------------------
    # Backward-compatible convenience - achat_completion (async)
    # ------------------------------------------------------------------

    async def achat_completion(
        self,
        model: str,
        messages: list[dict[str, str]],
        tools: list[dict] | None = None,
        stream: bool = False,
        **kwargs: Any,
    ):
        """Async convenience: compress + forward to LLM.

        Same as :meth:`chat_completion` but uses ``await`` for the LLM call.
        """
        result = await self.acompress(messages=messages, tools=tools, model=model)

        llm_kwargs: dict[str, Any] = {
            "model": model,
            "messages": result["messages"],
            "stream": stream,
            **kwargs,
        }
        if result["tools"]:
            llm_kwargs["tools"] = result["tools"]

        self._print("Forwarding to main LLM...")
        return await litellm.acompletion(**llm_kwargs)

    # ------------------------------------------------------------------
    # Session stats
    # ------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        """Return cumulative stats for this plugin instance.

        Useful for dashboards, cost monitoring, and debugging.
        """
        tokens_saved = self._total_original_tokens - self._total_final_tokens
        return {
            "total_requests": self._total_requests,
            "total_compressed": self._total_compressed,
            "total_original_tokens": self._total_original_tokens,
            "total_final_tokens": self._total_final_tokens,
            "total_tokens_saved": tokens_saved,
            "overall_reduction_pct": (
                (1 - self._total_final_tokens / max(self._total_original_tokens, 1)) * 100
            ),
            "cache_hits": self._total_cache_hits,
            "cache_size": self._cache.size if self._cache else 0,
        }
