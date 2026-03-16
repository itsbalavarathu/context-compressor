"""Compression metrics dataclass."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CompressionMetrics:
    """Structured record of what happened during a single compression pass.

    Attributes
    ----------
    original_tokens : int
        Estimated token count of the raw payload.
    stage1_tokens : int
        Estimated token count after the free, rule-based cleanup.
    stage2_tokens : int | None
        Estimated token count after SLM extraction (``None`` if Stage 2
        was skipped).
    final_tokens : int
        Token count of the compressed payload.
    compression_ratio : float
        ``final_tokens / original_tokens`` — lower is better.
    stage1_applied : bool
        Whether Stage 1 (rule-based) ran.
    stage2_applied : bool
        Whether Stage 2 (SLM extraction) ran.
    compressor_latency_ms : float
        Wall-clock milliseconds spent in the Stage-2 LLM call (0.0 if
        Stage 2 was skipped).
    original_chars : int
        Character count of the raw context blob fed to the pipeline.
    compressed_chars : int
        Character count of the final compressed context.
    tools_original : int
        Number of tool definitions provided as input.
    tools_selected : int
        Number of tool definitions after selection/pruning.
    """

    original_tokens: int = 0
    stage1_tokens: int = 0
    stage2_tokens: Optional[int] = None
    final_tokens: int = 0
    compression_ratio: float = 1.0
    stage1_applied: bool = False
    stage2_applied: bool = False
    compressor_latency_ms: float = 0.0
    original_chars: int = 0
    compressed_chars: int = 0
    tools_original: int = 0
    tools_selected: int = 0

    @property
    def token_reduction_pct(self) -> float:
        """Percentage of tokens saved (0–100)."""
        if self.original_tokens == 0:
            return 0.0
        return (1 - self.final_tokens / self.original_tokens) * 100

    @property
    def char_reduction_pct(self) -> float:
        """Percentage of characters saved (0–100)."""
        if self.original_chars == 0:
            return 0.0
        return (1 - self.compressed_chars / self.original_chars) * 100

    def summary(self) -> str:
        """One-line human-readable summary."""
        parts = [f"tokens: {self.original_tokens} → {self.final_tokens} ({self.token_reduction_pct:.0f}% reduction)"]
        if self.stage1_applied:
            parts.append(f"stage1: {self.stage1_tokens} tokens")
        if self.stage2_applied:
            parts.append(f"stage2: {self.stage2_tokens} tokens ({self.compressor_latency_ms:.0f} ms)")
        if self.tools_original > 0:
            parts.append(f"tools: {self.tools_original} → {self.tools_selected}")
        return " | ".join(parts)
