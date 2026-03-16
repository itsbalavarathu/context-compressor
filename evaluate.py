"""Performance benchmark for ContextCompressorPlugin.

Usage:
    export GROQ_API_KEY="gsk_..."   # or whichever provider key you need
    python evaluate.py
"""

import os
import time

import litellm

from context_compressor import ContextCompressorPlugin

# -- Config ------------------------------------------------------------------
COMPRESSOR = os.getenv("COMPRESSOR_MODEL", "groq/llama-3.1-8b-instant")
MAIN_MODEL = os.getenv("MAIN_MODEL", "groq/llama-3.3-70b-versatile")
THRESHOLD = 200  # low threshold so all scenarios trigger compression

plugin = ContextCompressorPlugin(
    compressor_model=COMPRESSOR,
    compression_threshold=THRESHOLD,
    max_summary_tokens=500,
    cache_max_size=256,
    verbose=False,  # quiet - we print our own formatted output
)

# -- Test document -----------------------------------------------------------
BASE_DOC = (
    "The Industrial Revolution, which began in Britain in the late 18th century, "
    "was a period of significant economic and technological transformation. "
    "It marked the shift from agrarian economies to industrialised urban societies. "
    "Key innovations included the steam engine by James Watt, the spinning jenny "
    "by James Hargreaves, and the power loom by Edmund Cartwright. "
    "The revolution spread from Britain to Europe and North America during the 19th century. "
    "Working conditions in early factories were harsh, with long hours and child labour common. "
    "The Factory Acts of 1833 and 1844 introduced regulations to protect workers. "
    "Railways transformed transportation, with George Stephenson's Rocket (1829) being a landmark. "
    "The revolution also spurred urbanisation, with cities like Manchester growing rapidly. "
    "Social consequences included the rise of the middle class and labour movements. "
    "Environmental impacts were severe, with air and water pollution becoming widespread. "
    "The Second Industrial Revolution (1870-1914) introduced electricity, steel, and petroleum. "
    "Assembly line production, pioneered by Henry Ford, revolutionised manufacturing. "
    "Telecommunications emerged with the telegraph (Samuel Morse) and telephone (Alexander Graham Bell). "
)

# -- Sample tools ------------------------------------------------------------
ALL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web for current information.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        },
    },
]

# -- Test scenarios ----------------------------------------------------------
SCENARIOS = [
    {
        "name": "1. Small doc, no tools",
        "doc_repeats": 1,
        "question": "What were the key innovations of the Industrial Revolution?",
        "tools": None,
    },
    {
        "name": "2. Medium doc + tool selection",
        "doc_repeats": 3,
        "question": "How did the Industrial Revolution affect working conditions?",
        "tools": ALL_TOOLS,
    },
    {
        "name": "3. Large doc + tool selection",
        "doc_repeats": 6,
        "question": "What was the Second Industrial Revolution?",
        "tools": ALL_TOOLS,
    },
    {
        "name": "4. Math question + tools",
        "doc_repeats": 2,
        "question": "What is 2024 minus 1762? How many years of industrial change?",
        "tools": ALL_TOOLS,
    },
    {
        "name": "5. Noisy doc + tools",
        "doc_repeats": 3,
        "question": "Who invented the steam engine?",
        "tools": ALL_TOOLS,
        "noise": (
            "\nhttps://en.wikipedia.org/wiki/Industrial_Revolution\n"
            "Wikipedia.org +12\n"
            "Britannica.com +5\n"
            "https://www.history.com/topics/industrial-revolution\n"
        ),
    },
]


def separator(char="-", width=70):
    print(char * width)


def run_scenario(scenario: dict, index: int):
    """Run one test scenario and print results."""
    name = scenario["name"]
    doc = BASE_DOC * scenario["doc_repeats"]
    if "noise" in scenario:
        doc += scenario["noise"] * scenario["doc_repeats"]
    question = scenario["question"]
    tools = scenario.get("tools")

    messages = [
        {
            "role": "system",
            "content": (
                "Answer using ONLY the information in the context provided. "
                "Do not add outside knowledge."
            ),
        },
        {
            "role": "user",
            "content": f"Document:\n\n{doc}\n\n{question}",
        },
    ]

    print(f"\n{'='*70}")
    print(f"  SCENARIO {index}: {name}")
    print(f"  Question: {question}")
    print(f"{'='*70}")

    # Step 1: Compress (library's job)
    t0 = time.perf_counter()
    result = plugin.compress(messages=messages, tools=tools)
    compress_ms = (time.perf_counter() - t0) * 1000

    m = result["metrics"]

    print(f"\n  [Compression]")
    print(f"  Original tokens:    {m.original_tokens:,}")
    print(f"  Stage 1 tokens:     {m.stage1_tokens:,}")
    if m.stage2_applied:
        print(f"  Stage 2 tokens:     {m.stage2_tokens:,}")
    else:
        print(f"  Stage 2:            skipped")
    print(f"  Final tokens:       {m.final_tokens:,}")
    print(f"  Token reduction:    {m.token_reduction_pct:.0f}%")
    if m.tools_original > 0:
        print(f"  Tools:              {m.tools_original} -> {m.tools_selected}")
        if result["tools"]:
            selected_names = [
                t.get("function", {}).get("name", "?") for t in result["tools"]
            ]
            print(f"  Selected tools:     {selected_names}")
    print(f"  Compress latency:   {compress_ms:.0f} ms")

    # Step 2: Call LLM (caller's job)
    t1 = time.perf_counter()
    llm_kwargs = {
        "model": MAIN_MODEL,
        "messages": result["messages"],
    }
    if result["tools"]:
        llm_kwargs["tools"] = result["tools"]

    response = litellm.completion(**llm_kwargs)
    llm_ms = (time.perf_counter() - t1) * 1000

    answer = response.choices[0].message.content or "[tool_call]"
    print(f"  LLM latency:        {llm_ms:.0f} ms")
    print(f"\n  Answer:\n{answer}")

    # Second call (cache)
    t2 = time.perf_counter()
    result2 = plugin.compress(messages=messages, tools=tools)
    cache_ms = (time.perf_counter() - t2) * 1000
    print(f"\n  [Cached call]")
    print(f"  Compress latency:   {cache_ms:.0f} ms (compressor: {result2['metrics'].compressor_latency_ms:.0f} ms)")

    return m


# -- Run all scenarios -------------------------------------------------------
print("\n" + "#" * 70)
print("  CONTEXT COMPRESSOR - PERFORMANCE EVALUATION")
print(f"  Compressor: {COMPRESSOR}")
print(f"  Main model: {MAIN_MODEL}")
print(f"  Threshold:  {THRESHOLD} tokens")
print("#" * 70)

all_metrics = []
for i, scenario in enumerate(SCENARIOS, 1):
    metrics = run_scenario(scenario, i)
    all_metrics.append((scenario["name"], metrics))
    time.sleep(2)  # rate-limit pause

# -- Summary table -----------------------------------------------------------
print(f"\n\n{'='*80}")
print("  SUMMARY")
print(f"{'='*80}")
print(f"  {'Scenario':<35} {'Orig':>6} {'Final':>6} {'Reduc':>6} {'Tools':>8} {'Latency':>8}")
print("-" * 80)
for name, m in all_metrics:
    tools_str = f"{m.tools_original}->{m.tools_selected}" if m.tools_original > 0 else "n/a"
    print(
        f"  {name:<35} {m.original_tokens:>6} {m.final_tokens:>6} "
        f"{m.token_reduction_pct:>5.0f}% {tools_str:>8} "
        f"{m.compressor_latency_ms:>7.0f} ms"
    )

# -- Session stats -----------------------------------------------------------
separator()
stats = plugin.stats()
print(f"\n  Session totals:")
print(f"    Total requests:       {stats['total_requests']}")
print(f"    Requests compressed:  {stats['total_compressed']}")
print(f"    Total tokens in:      {stats['total_original_tokens']:,}")
print(f"    Total tokens out:     {stats['total_final_tokens']:,}")
print(f"    Tokens saved:         {stats['total_tokens_saved']:,}")
print(f"    Overall reduction:    {stats['overall_reduction_pct']:.0f}%")
print(f"    Cache hits:           {stats['cache_hits']}")
print(f"    Cache size:           {stats['cache_size']}")
print()
