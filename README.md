# Context Compressor

A **context-compression + tool-selection engine** for LLM applications.
Compresses prompts and selects relevant tools, returning an optimised payload for the caller to send to any LLM.

## How It Works

```
Messages + Tools ──► Token estimate ──► Over threshold?
                                             │
                                        Yes  │  No ──► pass through
                                         ▼
                            ┌─ Stage 1 (free) ──────────┐
                            │  Rule-based cleanup:       │
                            │  URLs, dupes, whitespace   │
                            └────────────┬───────────────┘
                                         │
                                    Still over?
                                    Yes  │  No
                                     ▼    ▼
                          ┌─ Stage 2 (SLM) ──┐
                          │ Extractive copy   │   Stage 1
                          │ word-for-word     │   output
                          └────────┬──────────┘     │
                                   ▼                ▼
                          ┌─ Stage 3 (SLM) ──┐
                          │ Tool selection:   │
                          │ prune irrelevant  │
                          │ tool definitions  │
                          └────────┬──────────┘
                                   ▼
                    Return { messages, tools, metrics }
```

**Stage 1** (always runs, zero cost) — Strips URLs, citation artefacts, duplicate lines, and excess whitespace.

**Stage 2** (only when needed) — A cheap, fast SLM extracts relevant sentences **word-for-word**. No summarisation, no hallucination.

**Stage 3** (only when tools provided) — The SLM selects only the tools relevant to the user query, discarding the rest.

## Features

- **Three-stage pipeline** — free cleanup → LLM extraction → tool selection
- **Compression only** — returns optimised payload; caller handles the LLM call
- **Tool selection** — prunes irrelevant tools to save tokens
- **Accurate token counting** — `litellm.token_counter` with char-ratio fallback
- **Structured metrics** — `CompressionMetrics` dataclass on every call
- **Built-in caching** — same input is never compressed twice (TTL + FIFO eviction)
- **Graceful fallback** — compressor failure falls back to Stage 1 output
- **Async support** — `acompress()` / `achat_completion()` for asyncio apps
- **Session stats** — `plugin.stats()` returns cumulative token savings
- **Provider-agnostic** — works with any [litellm-supported model](https://docs.litellm.ai/docs/providers)

## Installation

```bash
pip install context-compressor
```

For local development:

```bash
git clone https://github.com/itsbalavarathu/context-compressor.git
cd context-compressor
pip install -e ".[dev]"
```

Set the API key for your chosen provider:

```bash
# Groq
export GROQ_API_KEY="gsk_..."

# OpenAI
export OPENAI_API_KEY="sk-..."

# Anthropic
export ANTHROPIC_API_KEY="sk-ant-..."

# Ollama / LM Studio — no key needed
```

See the [litellm provider docs](https://docs.litellm.ai/docs/providers) for the full list.

## Quick Start

### Basic compression

```python
from context_compressor import ContextCompressorPlugin
import litellm

plugin = ContextCompressorPlugin(
    compressor_model="groq/llama-3.1-8b-instant",
    compression_threshold=2000,
)

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Here is a very long document...\n\nWhat is the summary?"},
]

# Compress (library)
result = plugin.compress(messages=messages)

# Send to LLM (caller)
response = litellm.completion(
    model="groq/llama-3.3-70b-versatile",
    messages=result["messages"],
)
print(response.choices[0].message.content)
```

### Compression + tool selection

```python
tools = [
    {"type": "function", "function": {"name": "search_web", "description": "Search the web"}},
    {"type": "function", "function": {"name": "calculator", "description": "Do math"}},
    {"type": "function", "function": {"name": "get_weather", "description": "Get weather"}},
]

result = plugin.compress(messages=messages, tools=tools)

response = litellm.completion(
    model="groq/llama-3.3-70b-versatile",
    messages=result["messages"],
    tools=result["tools"],  # only relevant tools included
)
```

### Local compressor with Ollama (zero cloud cost)

```python
plugin = ContextCompressorPlugin(
    compressor_model="ollama/llama3",
    compression_threshold=2000,
)
```

### Async (FastAPI)

```python
from fastapi import FastAPI
from context_compressor import ContextCompressorPlugin
import litellm

app = FastAPI()
plugin = ContextCompressorPlugin(
    compressor_model="groq/llama-3.1-8b-instant",
    compression_threshold=2000,
    verbose=False,
)

@app.post("/chat")
async def chat(user_message: str):
    result = await plugin.acompress(
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": user_message},
        ],
        tools=my_tools,
    )
    response = await litellm.acompletion(
        model="groq/llama-3.3-70b-versatile",
        messages=result["messages"],
        tools=result["tools"],
    )
    return {"reply": response.choices[0].message.content}
```

### Checking metrics

```python
result = plugin.compress(messages=messages, tools=tools)
m = result["metrics"]

print(f"Tokens: {m.original_tokens} → {m.final_tokens} ({m.token_reduction_pct:.0f}% reduction)")
print(f"Stage 1: {m.stage1_applied}  Stage 2: {m.stage2_applied}")
print(f"Tools: {m.tools_original} → {m.tools_selected}")
print(m.summary())
```

### Session stats

```python
stats = plugin.stats()
print(f"Requests: {stats['total_requests']}")
print(f"Tokens saved: {stats['total_tokens_saved']:,}")
print(f"Cache hits: {stats['cache_hits']}")
```

### Convenience API (compress + LLM call)

```python
response = plugin.chat_completion(
    model="groq/llama-3.3-70b-versatile",
    messages=messages,
    tools=tools,
    stream=True,
)
```

## Configuration

| Parameter               | Default                        | Description                                             |
|-------------------------|--------------------------------|---------------------------------------------------------|
| `compressor_model`      | `"groq/llama-3.1-8b-instant"` | Cheap/fast model for Stage 2 and 3 (any litellm model). |
| `compression_threshold` | `3000`                         | Token count above which compression triggers.           |
| `max_summary_tokens`    | `500`                          | Max tokens the compressor may generate.                 |
| `chars_per_token`       | `4.0`                          | Fallback char-to-token ratio.                           |
| `cache_max_size`        | `256`                          | Max cache entries (`0` disables caching).               |
| `cache_ttl`             | `600.0`                        | Cache entry TTL in seconds.                             |
| `verbose`               | `True`                         | Print progress to stdout. Set `False` for production.   |

## Supported Providers

Any [litellm-supported provider](https://docs.litellm.ai/docs/providers) works out of the box:

| Provider      | Compressor example           | Main model example               |
|---------------|------------------------------|----------------------------------|
| **Groq**      | `groq/llama-3.1-8b-instant` | `groq/llama-3.3-70b-versatile`   |
| **OpenAI**    | `gpt-4o-mini`                | `gpt-4o`                         |
| **Anthropic** | `claude-3-haiku-20240307`    | `claude-sonnet-4-20250514`       |
| **Ollama**    | `ollama/llama3`              | `ollama/llama3:70b`              |
| **Azure**     | `azure/gpt-4o-mini`          | `azure/gpt-4o`                   |

## Running Tests

```bash
python -m pytest tests/ -v
```

## License

MIT
