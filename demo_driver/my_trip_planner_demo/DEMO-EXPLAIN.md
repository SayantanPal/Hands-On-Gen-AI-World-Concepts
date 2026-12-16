# Demo Guide — `sample_demo_my_trip_planner.py`

A quick map of every demo in [`sample_demo_my_trip_planner.py`](./sample_demo_my_trip_planner.py): what it runs, which wrapper/method it uses, whether the model calls tools, and what the "compare Coorg vs Manali" question (Q3 — the one that needs **two** tool rounds) does in each.

Toggle any of them in `main()`.

## All demos at a glance

| Demo function | Wrapper · method | Tool calling | Q3 (needs 2 rounds) | What it teaches |
|---|---|---|---|---|
| `demo_single_pass_limitation_using_langchain_llm` | `LangChainLLM` · `invoke_with_tools` | single-pass (1 round) | **silent empty/partial** (no crash — tools stay bound, but only one round runs) | single-pass limit, quiet failure mode |
| `demo_single_pass_limitation_using_raw_llm` | `RawLLM` · `generate_response_content` | single-pass (1 round) | **loud 400 crash** (`tools.pop` → "Tool choice is none, but model called a tool") | single-pass limit, loud failure mode |
| `demo_react_loop` | `RawLLM._client` via standalone `react_loop()` | multi-round loop | ✅ solved | the ReAct loop spelled out by hand (raw SDK) |
| `demo_react_loop_v2` | `RawLLM` · `invoke_with_multiple_tools_in_agentic_react_loop` | multi-round loop | ✅ solved | same loop, now **packaged on the class** |
| `demo_react_loop_langchain` | `LangChainLLM` (+ manual `bind_tools`) via `react_loop_langchain()` | multi-round loop | ✅ solved | the ReAct loop spelled out by hand (LangChain) |
| `demo_react_loop_langchain_v2` | `LangChainLLM` · `invoke_with_multiple_tools_in_agentic_react_loop` | multi-round loop | ✅ solved | same loop, now **packaged on the class** |
| `demo_prompt_template_chain_with_manual_tool_calling` | `LangChainLLM` · `chain()` | **none** (Python computes) | n/a (Goa only) | `chain()` text pipe — model only writes prose |
| `demo_prompt_template_chain_with_llm_implicit_tool_calling` | `LangChainLLM` · `invoke_with_tools` (bind only `compute_trip_cost`) | single grounded round | n/a (Goa only) | pre-resolve the fetch in Python → one reliable tool round |
| `demo_prompt_template_chain_with_llm_implicit_tool_calling_and_with_manual_seq_pipeline_cascading` | two `LangChainLLM` calls in sequence (stage-1 `invoke_with_tools` w/ tool → stage-2 `invoke_with_tools` no tool) | stage 1: one grounded round · stage 2: none | n/a (Goa only) | **cascading pipeline** — stage-1's answer becomes stage-2's input |

## The three questions

| | Question | Tool rounds needed | Single-pass? |
|---|---|---|---|
| **Q1** | "3-night Goa trip for 5 friends?" | 1 (one destination) | ✅ works |
| **Q2** | "₹8000 budget — can 4 afford 2 nights in Manali?" | 1 (one destination) | ✅ works |
| **Q3** | "Compare Coorg vs Manali — which is cheaper?" | 2+ (two destinations + a compare) | ❌ fails — needs a loop |

Q3 is the pivot: it's the question single-pass can't answer, and the one every ReAct-loop demo solves. Why it *structurally* needs ≥2 rounds is explained in [`LEARNER-NOTES.md`](./LEARNER-NOTES.md) §7.

## v1 vs v2 — same result, less code

The `*_v2` demos prove the hand-rolled loops (`react_loop` / `react_loop_langchain`) are now reusable methods on the classes:

| | v1 (`demo_react_loop*`) | v2 (`*_v2`) |
|---|---|---|
| Loop location | hand-rolled in the demo (`react_loop` / `react_loop_langchain`) | inside the class method `invoke_with_multiple_tools_in_agentic_react_loop` |
| LangChain binding | manual `lc._llm.bind_tools(...)` | constructor `LangChainLLM(tools=TOOLS)` |
| Demo code | ~30 lines of orchestration | one call |
| Result | identical | identical |

Both v1 and v2 are kept on purpose: v1 is the "see every message and API call" teaching version; v2 is the packaged reuse you'd actually ship.

## Cascading pipeline — chaining two LLM calls

`demo_prompt_template_chain_with_llm_implicit_tool_calling_and_with_manual_seq_pipeline_cascading`
shows a different shape from everything above: instead of fixing *one* question, it runs **two
LLM stages in sequence**, wiring the first's output into the second's input — a manual
prompt-chain (cascade).

```
DB fetch (Python)
      │
      ▼
Stage 1  LangChainLLM(tools=[compute_trip_cost]).invoke_with_tools(...)
         → model calls the tool, returns a cost breakdown + "COST_PER_PERSON: <n>"
      │   result["text"]  ──────────────────────────────┐
      ▼                                                  │ (handoff)
Stage 2  LangChainLLM().invoke_with_tools(...)   ← NO tools (pure judgment)
         prompt contains {budget_cost_breakdown} = stage-1's text
         → model replies "GO" / "NOT YET" + one suggested change
```

Key points for a learner:

- **Different roles per stage.** Stage 1 is "trip planner" *with* a tool; stage 2 is the
  "money-minded friend" *with no tool*. Each stage is its own `LangChainLLM` with its own
  prompt — you don't reuse one instance.
- **The handoff is manual.** `budget_cost_breakdown = stage1_result["text"]` then passed as a
  template variable to stage 2. *You* orchestrate the sequence in Python — no agent framework.
- **Stage 2 binds no tool on purpose.** It only judges from stage-1's prose, so a tool would
  be dead weight (and risk a stray guessed call). Pick tools per stage by what that stage needs.
- **How it differs from a ReAct loop:** a loop runs the *same* model over multiple tool rounds
  for *one* question; a cascade chains *different* LLM calls (different roles/prompts), each a
  complete answer feeding the next. Loop = depth within one task; cascade = breadth across tasks.

## Which `LangChainLLM` call to use inside a ReAct loop

When writing a ReAct agent loop (like `ReActAgent` in `gen_ai_core/agents/simple_react_agent.py`),
you need a call that returns the raw `AIMessage` — with `tool_calls` intact — so the loop can
inspect it and decide whether to continue. Not every method does that:

```
  ┌──────────────────────────────────────┬─────────────────────────────────────────────────────────────┬───────────────────────────────────────────────────────────────────┐
  │                Method                │                        What it does                         │                          Good for ReAct?                          │
  ├──────────────────────────────────────┼─────────────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────┤
  │ self.llm.invoke(prompt)              │ Plain text, no tools, uses _llm_base                        │ No                                                                │
  ├──────────────────────────────────────┼─────────────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────┤
  │ self.llm.invoke_with_tools(messages) │ One round of tool calling + summary — stops after one round │ No — the ReAct loop needs raw AIMessage back, not a final summary │
  ├──────────────────────────────────────┼─────────────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────┤
  │ self.llm.chain(prompt).invoke(...)   │ LangChain pipe, text-only, _llm_base                        │ No                                                                │
  ├──────────────────────────────────────┼─────────────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────┤
  │ self.llm._llm.invoke(messages)       │ Raw tool-bound model, returns AIMessage with tool_calls     │ Yes — but uses a private attribute (_llm)                         │
  ├──────────────────────────────────────┼─────────────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────┤
  │ self.llm.invoke_raw(messages)        │ Same as above via a public wrapper method                   │ Yes — preferred; hides the private attribute                      │
  └──────────────────────────────────────┴─────────────────────────────────────────────────────────────┴───────────────────────────────────────────────────────────────────┘
```

`invoke_raw(messages)` is now a public method on `LangChainLLM` that does exactly
`return self._llm.invoke(messages)` — it keeps the private attribute inside the class
where it belongs, and gives callers a clean, stable name.

## Why there is no `chain_with_tools()` — `chain()` vs `invoke_with_tools()`

**What `chain()` does today**

```python
prompt | self._llm_base | StrOutputParser()
```

`_llm_base` has no tools bound, and `StrOutputParser` extracts plain text. The pipe returns a
`RunnableSequence` whose `.invoke({variables})` gives you a `str`.

**The tool-calling equivalent would be**

```python
prompt | self._llm | ToolsAgentOutputParser()
```

LangChain does expose `ToolsAgentOutputParser` (and the higher-level `create_tool_calling_agent`
\+ `AgentExecutor`), which lets you build a chain that also handles tool execution. But there are
real problems with this shape for this codebase:

```
  ┌────────────────┬───────────────────────────────────────────┬────────────────────────────────────────┐
  │                │     chain(prompt).invoke(vars) style      │    invoke_with_tools(prompt, vars)     │
  ├────────────────┼───────────────────────────────────────────┼────────────────────────────────────────┤
  │ Output type    │ str (after StrOutputParser)               │ dict with text + tool_calls log        │
  ├────────────────┼───────────────────────────────────────────┼────────────────────────────────────────┤
  │ Tool execution │ needs AgentExecutor wrapping the chain    │ done in plain Python inside the method │
  ├────────────────┼───────────────────────────────────────────┼────────────────────────────────────────┤
  │ Transparency   │ tool calls are hidden inside the executor │ each tool call logged explicitly       │
  ├────────────────┼───────────────────────────────────────────┼────────────────────────────────────────┤
  │ Teaching value │ hides the loop                            │ shows every round clearly              │
  ├────────────────┼───────────────────────────────────────────┼────────────────────────────────────────┤
  │ Debuggability  │ harder to inspect intermediate steps      │ tool_calls list is returned            │
  └────────────────┴───────────────────────────────────────────┴────────────────────────────────────────┘
```

The real issue: `chain()` using `StrOutputParser` already throws away the `AIMessage` structure.
To add tools you'd swap to `ToolsAgentOutputParser` and wrap in `AgentExecutor` — at which point
you've replaced 15 lines of readable Python loop with an opaque LangChain agent abstraction.
That's the opposite of what this codebase teaches.

`chain()` builds a pipe: `prompt | model | StrOutputParser()`

The pipe is designed to terminate in a string. To add tool execution you'd need to swap
`StrOutputParser` for `ToolsAgentOutputParser` and wrap the whole thing in `AgentExecutor` —
that's LangChain's agent framework, which:

1. **Hides the loop** — `AgentExecutor` runs the tool-call rounds internally; you can't see or control each turn.
2. **Hides the tool calls** — no `tool_calls` list comes back, just a final `str`.
3. **Throws away `AIMessage` structure** — `StrOutputParser` discards it; to get it back you'd have to remove the parser, which breaks the chain contract.
4. **Replaces readable Python with framework magic** — `invoke_with_tools` is ~15 lines of explicit `for tc in response.tool_calls` loop; `AgentExecutor` is an opaque black box that does the same thing invisibly.

The core mismatch: `chain()` is a *data pipeline* (`input → transform → output`). Tool calling
is a *conversation loop* (`call → result → call again → …`). Those are fundamentally different
shapes. LangChain's `AgentExecutor` forces the loop into a pipeline by hiding it — which works
in production but destroys the teaching value this codebase is built around.

`invoke_with_tools` and `invoke_with_multiple_tools_in_agentic_react_loop` keep every round
visible on purpose.

## Where each method lives

- `RawLLM` / `LangChainLLM` and their methods: [`gen_ai_core/llm/`](../../gen_ai_core/llm/) — see [`USAGE.md`](../../gen_ai_core/llm/USAGE.md) for the full API reference.
- The single-pass vs batching vs ReAct concepts (dependency graphs, non-determinism, the two failure faces): [`LEARNER-NOTES.md`](./LEARNER-NOTES.md).
