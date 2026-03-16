"""
Context Compressor Plugin
~~~~~~~~~~~~~~~~~~~~~~~~~

A context-compression + tool-selection engine for LLM applications.

The library compresses prompts (system, user, history) and selects
relevant tools, then returns the optimised payload to the caller.
The caller is responsible for sending the result to the main LLM
and handling tool execution.

Stage 1: Free rule-based cleanup (URLs, duplicates, whitespace).
Stage 2: SLM extractive compression (word-for-word extraction, no hallucination).
Stage 3: SLM tool selection (prune irrelevant tools to save tokens).
"""

from context_compressor.cache import CompressionCache
from context_compressor.metrics import CompressionMetrics
from context_compressor.plugin import ContextCompressorPlugin

__all__ = [
    "ContextCompressorPlugin",
    "CompressionMetrics",
    "CompressionCache",
]
