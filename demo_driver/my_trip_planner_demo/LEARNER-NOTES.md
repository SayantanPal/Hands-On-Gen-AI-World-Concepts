# Learner's Note — Non-Deterministic Tool Batching & the Single-Pass Trap

> **TL;DR** — Whether a question survives *single-pass* tool calling is **not a property
> of the question alone, nor of RawLLM vs LangChain**. It depends on a runtime decision
> the model makes freshly on every call: *"Do I fire all my tool calls in one batch, or
> do I call one tool, look at the result, then call the next?"* That decision is
> **non-deterministic**. Q1 and Q2 land on different sides of it from run to run. Q3 is
> the one question in this demo that is **structurally** immune to the batching trick —
> it will need multiple rounds *every single time*, and the note below explains exactly why.

---

## 1. What we actually observed

Running the single-pass demos (`demo_single_pass_limitation_using_langchain_llm` /
`demo_single_pass_limitation_using_raw_llm`) produced this (abbreviated):

```
[OK] Q1 (LangChainLLM.invoke_with_tools):
     "How much will a 3-night Goa trip cost for 5 friends?"
     Tools used: ['fetch_place']
     A: ...                       ← EMPTY answer (no crash, but no result either)

[OK] Q2 (RawLLM.generate_response_content):
     "We have a budget of ₹8000 per person. Can 4 friends afford a 2-night Manali trip?"
     Tools used: ['fetch_place']
     A: "Short answer: No ..."     ← FULL, correct answer

[FAIL] Q3 (RawLLM.generate_response_content):
     "Compare Coorg vs Manali for 6 friends, 4 nights. Which is cheaper?"
     CRASHED: 400 - Tool choice is none, but model called a tool
```

Three questions, same two tools (`fetch_place`, `compute_trip_cost`), same single-pass
engine family — **three different outcomes**. The rest of this note explains why.

---

## 2. The core concept: *parallel (batched)* vs *sequential (multi-round)* tool calls

When a model is given tools, each turn it can reply with **zero, one, or many** tool calls.

- **Parallel / batched** — the model emits *several* tool calls in **one** assistant
  message. The harness runs them all, feeds every result back together, and the model
  continues. This is what OpenAI calls *parallel function calling* (on by default;
  toggled with `parallel_tool_calls`).
- **Sequential / multi-round** — the model emits **one** tool call, waits to see its
  result, *then* decides what to call next. This needs a **loop** that keeps tools
  available across turns (a **ReAct loop**).

> From OpenAI's function-calling guide:
> *"The model may choose to call multiple functions in a single turn... developers manage
> dependencies by executing the tool-calling loop iteratively: receive calls, execute them,
> return results, and let the model decide whether additional calls are needed."*

**Single-pass** (what `RawLLM.generate_response_content()` and
`LangChainLLM.invoke_with_tools()` do) allows **exactly one** round of execution:

```
call 1  →  model emits tool_calls  →  we execute them  →  call 2 (tools REMOVED) → must be text
```

So single-pass only succeeds if **everything the model needs fits into that one batch**.

---

## 3. The right mental model: a *dependency graph*

Draw each question as a graph of "what must happen before what":

```
Q1 / Q2  (one destination)              Q3  (compare two destinations)

  fetch_place(X)                          fetch_place(Coorg)   fetch_place(Manali)
       │  (prices)                              │                    │
       ▼                                        ▼                    ▼
  compute_trip_cost(...prices...)        compute(Coorg)        compute(Manali)
       │                                        └────────┬───────────┘
       ▼                                                 ▼
   final text answer                         COMPARE → "which is cheaper?"  ← REDUCE step
```

The key feature of a graph edge (`A → B`) is a **data dependency**: `compute_trip_cost`
needs the *real prices* that only `fetch_place` can return. You cannot run `B` correctly
until `A`'s result exists.

A **batch** can only contain nodes that have **no unresolved dependency between them**.
That is the whole game.

---

## 4. Why Q2 "worked" in a single pass — the *lucky-guess batch*

Q2 has a `fetch → compute` dependency, just like Q1. So how did it finish in one round?

Because the model **did not actually wait for the fetch result**. It emitted a batch like:

```jsonc
// one assistant message, TWO tool calls fired together:
fetch_place("Manali")
compute_trip_cost(room_price_per_night=2500, travel_cost_per_person=9000,
                  daily_spend_per_person=1300, people=4, nights=2, budget_per_person=8000)
```

Notice the `compute_trip_cost` arguments are **already filled with numbers** — numbers the
model pulled from its **own training knowledge** of roughly what Manali costs, *not* from
the `fetch_place` call sitting right next to it. In effect the model **guessed** the prices
so it could collapse a 2-layer graph into a 1-layer batch.

### ⚠️ The deep, uncomfortable insight

**In that batched call, the `fetch_place` result arrived too late to matter.**
`compute_trip_cost` ran on **guessed** prices, and the fetch was essentially wasted.

It only *looked* correct because **this demo deliberately seeded the database with the same
well-known numbers the model already knows** (see `DESTINATIONS` and `data/*.csv` — Manali =
room 2500, travel 9000, daily 1300). The guess matched the DB *by construction*.

> **In the real world, your DB holds prices the model has never seen** (live inventory,
> your negotiated rates, today's surge pricing). A batched `compute` on guessed numbers
> would then return a **confidently wrong** answer — and single-pass would **never crash**,
> so you'd never notice. This is the dangerous failure mode: *silent wrongness beats a loud
> crash only until it ships to production.*

---

## 5. Why Q1 "failed" under LangChain single-pass — the *honest sequential* choice

Q1 is structurally identical to Q2 (`fetch → compute → answer`). Yet this run produced an
**empty answer**. Why?

Because on *this* run the model chose the **honest, sequential** strategy:

```
Round 1:  fetch_place("Goa")            ← "let me get the REAL prices first"
          (result comes back)
Round 2:  wants compute_trip_cost(...)  ← but invoke_with_tools() does only ONE round
```

`invoke_with_tools()` executes round 1, hands the fetch result back to the model, and the
model's *second* reply is... another tool call (`compute_trip_cost`). But single-pass has
no third turn, and the code reads `final.content`, which is **empty** because the model
answered with a tool call, not text. Result: `A: ...` (nothing).

This is the **same single-pass limitation as the Q3 crash**, wearing a quieter mask:

| Engine | When the model under-fetches in single-pass | Symptom |
|---|---|---|
| `RawLLM` (OpenAI/Groq raw) | 2nd turn has tools **removed** (`kwargs.pop("tools")`) but model still calls one | **Loud 400 crash** |
| `LangChainLLM.invoke_with_tools` | 2nd turn's tool call is simply never executed | **Silent empty answer** |

---

## 6. The headline: there are **TWO** dice rolls, not one

The difference between Q1 and Q2 was the model's **strategy**, not the question and not the
SDK. But "strategy" is really **two separate decisions the model re-rolls on every single
call** — and only one of them has an off switch.

```
Every tool-calling turn, the model silently decides:

  Layer 1 — BATCHING:            "How MANY tool calls do I fire this turn — one, or several?"
  Layer 2 — SELECTION & ORDER:   "WHICH tool do I fire, and in WHAT order?"
```

| Layer | Who controls it | Lever |
|---|---|---|
| **1 — Batching** | You *can* pin it | `parallel_tool_calls=False` → at most one tool per turn |
| **2 — Selection & ordering** | **Nobody.** The model decides fresh every call. | *There is no lever.* |

Here is the whole demo's behaviour seen through those two layers. Take the Manali question
and watch every path it can take.

### Setting A — `parallel_tool_calls = True` (the default, what we ran)

The model is *allowed* to fire several tools at once, but is never *forced* to. Three
different runs can produce three different outcomes:

```
Run ①  turn 1 fires:  [ fetch_place("Manali") ,  compute_trip_cost(room=2500, travel=9000, ...) ]
        → both in ONE batch. compute's numbers were GUESSED (the fetch result isn't back yet).
        → turn 2 summarises → looks grounded, but the fetch was decorative.
        → right ONLY because our DB happens to match the guess (see §4).

Run ②  turn 1 fires:  [ fetch_place("Manali") ]        ← just the fetch
        → turn 2 has tools removed → model still wants compute → CRASH / empty.

Run ③  turn 1 fires:  [ compute_trip_cost(room=2500, ...) ]   ← pure guess, no fetch at all
        → turn 2 summarises → "works", but fetch_place never even ran.
```

> **The sharp point you raised:** even with batching ON and the model calling *both* tools
> at once (Run ①), nothing makes it feed the fetch result into `compute`. The harness does
> exactly one round, so the fetch and the compute happen *simultaneously* — the compute
> can only use **guessed** numbers. **The grounding step is missing, so LLM
> non-determinism decides whether the answer is right.**

### Setting B — `parallel_tool_calls = False`

Batching (Layer 1) is now off: one tool per turn, guaranteed. But **Layer 2 still rolls** —
the model still chooses *which* one tool:

```
Run ④  turn 1:  fetch_place("Manali")   → turn 2 stuck (tools gone) → CRASH / empty.
Run ⑤  turn 1:  compute_trip_cost(guessed)  → turn 2 summarises → guess-based "success".
```

So forcing `False` deletes Runs ① and ③ (anything with two calls in a turn) but **cannot
delete Run ⑤** — the model is still free to *open* with a guessed `compute_trip_cost` and
skip the fetch entirely. **You closed Layer 1; Layer 2 is still wide open.**

### The one-line conclusion

`parallel_tool_calls` is a **Layer-1 lever only**. No setting — not `temperature=0`, not a
stern prompt — turns Layer 2 into a guarantee. (Those nudge the *odds*: a prompt like "use
the database for exact prices" makes a fetch-first run more *likely*, never *certain*.)

**You cannot configure correctness out of a missing loop.** As long as the harness stops
after one round, which run you get — grounded, crashed, or confidently-wrong — is left to
the dice.

---

## 7. Why Q3 is the one question that is **structurally guaranteed** to need a loop

Q2 escaped via a guess-and-batch. Why can't Q3 do the same trick? Two compounding reasons —
the second is the decisive, *structural* one.

### Reason A — it would have to guess *twice as much*, for a task that punishes guessing
To collapse Q3 into one batch, the model would have to hallucinate the **full price set for
BOTH** Coorg *and* Manali, correctly, simultaneously. That is a far longer-odds gamble than
Q2's single guess. And a question whose entire point is *"which is cheaper?"* is exactly the
kind of accuracy-sensitive task where models are trained to **fetch authoritative data
first** rather than wing it. So in practice the model fetches — and the moment it fetches
before computing, it has committed to a second round.

### Reason B — the question contains a **REDUCE step that cannot live in the input batch**
This is the ironclad part. "Which is cheaper?" is a **reduction/aggregation** over a set:

```
answer = argmin( cost(Coorg), cost(Manali) )
```

A reduction is the model's **reasoning performed *after* its inputs exist**. You cannot emit
"compare these two totals" as a tool call *in the same batch that is supposed to produce
those totals* — the totals don't exist yet when the batch is formed. The comparison is,
by definition, a **later turn**.

So even in the most aggressive imaginable batch, Q3's dependency graph has an irreducible
depth:

```
   (fetch ∥ fetch)  →  (compute ∥ compute)  →  REDUCE/compare
   └── layer 1 ──┘      └──── layer 2 ────┘     └─ layer 3 (pure reasoning) ─┘
```

There is **no flattening** of a 3-layer graph where the final layer is a reduction over the
outputs of the middle layer. A single round of tool execution can satisfy **at most one
layer of fetches plus a batch of guessed computes** — it can never also perform the
after-the-fact comparison. Hence:

> **Q3 needs ≥ 2 rounds on every run, for every model, at every temperature. It is not a
> matter of luck — it is a matter of graph shape.** Q1 and Q2 *can* get lucky; Q3 cannot.

(Contrast with Q1/Q2: a *single* `fetch → compute → answer` chain where the final "answer"
is just prose summarizing one compute. A model willing to guess can fold the fetch away and
produce that prose in round 2. Q3's final step isn't prose summarizing one result — it's a
decision *over multiple results*, which forces the extra round.)

---

## 8. The fix — a ReAct loop (keep tools available until the model stops asking)

The cure for all three failure shapes (crash, empty, silent-wrong) is the same: stop doing
one round, and **loop** — re-sending the tools on every turn — until the model replies with
plain text and no tool calls.

```
while model keeps emitting tool_calls (up to max_iterations):
    run the tool calls
    append results
    call the model again  ← tools STILL available
return the first turn that has text and no tool_calls
```

That is exactly what `react_loop()` (raw SDK) and `react_loop_langchain()` (LangChain) do in
`sample_demo_my_trip_planner.py`. In a ReAct loop:

- Q1 safely does `fetch → compute → answer` across rounds.
- Q2 works whether the model batches *or* sequences.
- Q3 does `fetch Coorg → fetch Manali → compute → compute → compare`, no crash.

ReAct trades cost for correctness: single-pass is exactly 2 API calls; a loop is `2 + 2N`
in the worst case (`N` = rounds). Most questions need 1–3 rounds.

> **Also available as a reusable method.** The same loop is packaged on both wrappers as
> `invoke_with_multiple_tools_in_agentic_react_loop(prompt, variables=None, *, max_iterations=5)`
> — `RawLLM` (openai/groq/ollama) and `LangChainLLM`. Both accept a `Prompt` *or* a
> `ChatPromptTemplate` (+ variables) and return `{text, tool_calls, iterations, latency_ms}`.
> The `react_loop*` demo functions above are the same logic, spelled out step-by-step.

---

## 9. A second cure — pre-resolve the dependency in code (single leaf tool)

The ReAct loop (§8) tames a multi-layer graph by adding *rounds*. There is a second cure
that needs **no loop at all**: shrink the graph the model sees by **doing the upstream steps
in Python**.

`demo_prompt_template_chain_with_llm_implicit_tool_calling` (the "v2" demo) does exactly this.
Instead of binding both tools and hoping, it:

1. **Fetches the DB record in Python** (`fetch_place_fast`) — resolving the `fetch → compute`
   edge's input half *before* the model is involved.
2. **Binds ONLY `compute_trip_cost`** and puts the real prices in the prompt.
3. Lets the model make **one** tool call.

**Mechanism (full reuse — no hand-rolled orchestration):** v2 binds the tool via the
constructor, `LangChainLLM(tools=[compute_trip_cost])`, and delegates the whole single-pass
flow to `invoke_with_tools()`. That method is datatype-flexible — it accepts a `Prompt`, a
`ChatPromptTemplate` (+ a variables dict), a pre-built message list, or a plain `str` — so v2
can hand it the **mix it wants**: system = a `Prompt` RCTFC scaffold, human = a
`ChatPromptTemplate` with `{slots}`, filled from one `variables` dict:

```python
lc = LangChainLLM(tools=[compute_trip_cost])   # bare LangChain tool — no TOOLS_MAP wrapper
result = lc.invoke_with_tools(chat_prompt_template, {**db_record, "people": people, ...})
```

No manual `bind_tools`, no manual invoke→execute→invoke loop — the class owns both.

> **Tool shapes:** `LangChainLLM(tools=...)` accepts **either** a bare LangChain tool
> (`StructuredTool`, which carries its own `.name` + schema) **or** a RawLLM-style dict
> (`{"name", "description", "parameters", "function"}`). The dict form is only needed when
> the same tool list must also feed RawLLM / the ReAct demos; for a pure-LangChain path, the
> bare tool is the cleaner choice.

The graph the model now faces:

```
[Python fetch]  →  compute_trip_cost  →  answer      (ONE tool layer)
```

A single tool round is enough — **and it's reliable, not luck-based** (contrast the §4/§6
gambles):

- **Only one tool is bound** → Layer-1 batching is moot and Layer-2 ordering is trivial. The
  two dice of §6 stop rolling: there is nothing to mis-batch or mis-order.
- **The real DB prices are in the prompt** → the single `compute` runs on grounded data, not
  a training-knowledge guess. The §4 silent-wrongness trap cannot trigger, because there is
  no competing fetch whose result arrives too late — the data is already resolved.

Verified single round (Goa, 5 friends, 3 nights, ₹8000 budget):

```
[single tool round] compute_trip_cost({room 3000, travel 2800, daily 1500, people 5, nights 3, budget 8000})
    → {total_per_person: 12700.0, ...}
[Answer] ... total cost of ₹12,700 per person ... ₹4,700 over budget.
         COST_PER_PERSON: 12700.0
```

### Three ways to handle the same work — pick by shape

| Approach | Tool calls by the model | When to use |
|---|---|---|
| **v1** `demo_prompt_template_chain_with_manual_tool_calling` | **zero** — Python fetches AND computes; model only writes prose | You want the model purely as a writer; no risk it re-does the math |
| **v2** `demo_prompt_template_chain_with_llm_implicit_tool_calling` | **one** grounded call to a single leaf tool | Upstream deps resolvable in code; one computation left for the model |
| **ReAct loop** `react_loop*` | **N rounds** | Genuinely multi-layer / multi-entity (e.g. Q3's reduce) that you can't or won't pre-resolve |

### The unifying idea

ReAct and "pre-resolve in code" are **two levers on the same dependency graph** (§3):

- The **loop** keeps tools available across rounds, so the model can *walk* a multi-layer
  graph itself.
- **Pre-resolving** *flattens* the graph before the model runs, so a single pass is all that
  is left.

> **Rule of thumb:** every tool-layer you resolve in Python is a round you don't have to
> gamble on. If you can resolve the upstream fetches yourself and only one leaf computation
> remains, single-pass is both simpler and safer than a loop. Reach for the loop when the
> graph genuinely can't be flattened ahead of time — like Q3's *reduce* over results the
> model can only get at runtime.

*(Side note: even Q3 could go single-pass if Python pre-fetched **both** destinations and
bound only `compute_trip_cost` — the two computes are independent, so the model can batch
them in one round and do the "which is cheaper" compare in its summary. The loop is only
unavoidable when you can't pre-resolve the fetches.)*

---

## 10. A third shape — cascading LLM calls (a manual prompt-chain pipeline)

§8 (the loop) and §9 (pre-resolve) were both about getting **one** question answered. This
section is a different axis: chaining **several LLM calls in sequence**, where each stage is a
*complete* answer that becomes the next stage's input. The demo is
`demo_prompt_template_chain_with_llm_implicit_tool_calling_and_with_manual_seq_pipeline_cascading`.

```
DB fetch (Python)
      │
      ▼
Stage 1  LangChainLLM(tools=[compute_trip_cost]).invoke_with_tools(...)
         → trip-planner role; one grounded tool round (the §9 pattern)
         → returns a cost breakdown ending "COST_PER_PERSON: <n>"
      │   result["text"]  ──────────────────────────────┐
      ▼                                                  │  (manual handoff)
Stage 2  LangChainLLM().invoke_with_tools(...)   ← NO tools (pure judgment)
         → "money-minded friend" role; reads stage-1's text as {budget_cost_breakdown}
         → replies "GO" / "NOT YET" + one suggested change
```

What's new here, and why it matters:

- **Each stage is its own LLM with its own role and its own tool set.** Stage 1 plans *with* a
  tool; stage 2 judges *without* one. You don't reuse a single instance — you build the right
  `LangChainLLM` for each step.
- **The handoff is manual and explicit:** `budget_cost_breakdown = stage1["text"]`, then passed
  as a template variable into stage 2. *You* sequence the steps in Python — there's no agent or
  framework pipeline deciding the order. (Feeding model text into a `{slot}` is safe: the
  f-string formatter substitutes the value, it does not re-parse it for braces — see §9's brace
  note, which is about the *template literal*, not the value.)
- **Bind tools per stage by need.** Stage 2 gets no tool on purpose: it only reasons over
  stage-1's prose, so a bound tool would be dead weight and could trigger a stray guessed call.

### Loop vs cascade — don't confuse them

| | ReAct loop (§8) | Cascade (this section) |
|---|---|---|
| Repeats… | the **same** model over multiple tool rounds | **different** LLM calls, one after another |
| Scope | **one** question answered via several tool steps | **several** sub-tasks, each a full answer |
| Axis | **depth** within a task | **breadth** across tasks |
| Who decides order | the model (keeps calling tools until done) | **you** (hard-wired in Python) |

Reach for a cascade when a workflow has **distinct stages with distinct roles** — plan →
critique, draft → refine, extract → decide, compute → judge (this demo). Each stage's output is
a deliberate, inspectable artifact you can log, validate, or swap.

> **Cost note:** a cascade is N separate LLM calls, so N× latency and cost — and stage *k*
> depends on stage *k−1*'s text being parseable. Keep each handoff explicit (a named variable,
> a clear marker like `COST_PER_PERSON:`) rather than hoping the next model re-extracts it.

---

## 11. Flashcards (quiz yourself)

1. **Q:** Did RawLLM beat LangChain on Q2, or did LangChain fail Q1?
   **A:** Neither — the SDKs were incidental. The model *batched* on Q2 and *sequenced* on
   Q1. A re-run can flip both.

2. **Q:** When a model batches `fetch_place` and `compute_trip_cost` together, where did
   `compute`'s price arguments come from?
   **A:** The model's **training-knowledge guess**, not the fetch result (which arrives too
   late in the same batch). Correct here *only* because the demo DB was seeded to match.

3. **Q:** Which is more dangerous in production — RawLLM's crash or LangChain's empty answer?
   **A:** Both are visible. The *truly* dangerous case is a **batched guess that doesn't
   crash and returns a confidently wrong number** when the real DB differs from the model's
   guess.

4. **Q:** Why can't Q3 ever be rescued by batching?
   **A:** Its final step is a **reduction** ("which is cheaper") over two computed totals.
   A reduction is reasoning done *after* inputs exist, so it can't share a batch with the
   calls that produce those inputs. The graph has an irreducible 3rd layer → ≥ 2 rounds
   always.

5. **Q:** Does `parallel_tool_calls = false` guarantee Q1/Q2 behave safely?
   **A:** No. It closes **Layer 1** (no batching), but **Layer 2** still rolls — the model
   can still open with a guessed `compute_trip_cost` and skip the fetch. The only thing that
   makes Layer-2 non-determinism *harmless* is a ReAct loop, not a setting.

6. **Q:** `demo_prompt_template_chain_with_llm_implicit_tool_calling` (the "v2" demo) binds only
   `compute_trip_cost` and succeeds in a single pass — why is that reliable when Q1's single-pass
   wasn't?
   **A:** Python pre-fetched the DB record, so the `fetch → compute` dependency is gone before
   the model runs. Only one leaf tool remains (one round), and the real prices are in the
   prompt, so the compute is grounded, not guessed. You flattened the graph in code instead
   of walking it with a loop.

7. **Q:** How is a cascade (§10) different from a ReAct loop (§8) — aren't both "multiple calls"?
   **A:** A loop repeats the **same** model over tool rounds to finish **one** question (depth);
   a cascade chains **different** LLM calls, each a complete answer feeding the next (breadth).
   In the loop the *model* decides when to stop; in a cascade *you* hard-wire the stage order in
   Python.

---

## 13. Why there is no `chain_with_tools()` — `chain()` vs `invoke_with_tools()`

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

| | `chain(prompt).invoke(vars)` style | `invoke_with_tools(prompt, vars)` |
|---|---|---|
| Output type | `str` (after `StrOutputParser`) | `dict` with `text` + `tool_calls` log |
| Tool execution | needs `AgentExecutor` wrapping the chain | done in plain Python inside the method |
| Transparency | tool calls are hidden inside the executor | each tool call logged explicitly |
| Teaching value | hides the loop | shows every round clearly |
| Debuggability | harder to inspect intermediate steps | `tool_calls` list is returned |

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

---

## 14. `TOOLS` vs `TOOLS_ANNOTATED` — why there are two tool lists for the same functions

You will notice `my_trip_planner.py` defines two separate tool lists that point at the
**same underlying functions**:

```python
TOOLS            = [{"name": "fetch_place", "description": ..., "parameters": ..., "function": fetch_place_fast}, ...]
TOOLS_ANNOTATED  = [fetch_destinations, list_destinations, compute_trip_cost]   # @tool-decorated StructuredTools
```

They are not duplicates — they exist because `RawLLM` and `LangChainLLM` / `ReActAgent`
speak **different tool formats**.

### The two formats

**`TOOLS` — plain JSON schema dicts (RawLLM format)**

```python
{
    "name":        "fetch_place",
    "description": "...",
    "parameters":  {...},   # JSON Schema object
    "function":    fetch_place_fast,   # plain Python callable
}
```

`RawLLM` reads this dict directly — `t["name"]`, `t["function"]`, `t["parameters"]`.
It converts the dicts to the OpenAI/Groq/Anthropic wire format (`{"type": "function", "function": {...}}`).
It calls the function as `fn(**args)` or `fn.invoke(args)` depending on whether it has `.invoke`.

**`TOOLS_ANNOTATED` — LangChain `@tool` / `StructuredTool` objects (LangChain format)**

```python
@tool
def fetch_destinations(place: str) -> dict:
    """..."""
    return fetch_place_fast_2(place)
```

The `@tool` decorator wraps the function in a `StructuredTool` object that carries:
- `.name` — inferred from the function name
- `.description` — inferred from the docstring
- `.args_schema` — auto-generated from the type annotations (Pydantic model)

`LangChainLLM` and `ReActAgent` call `model.bind_tools(tools)` which LangChain handles
natively for `StructuredTool` objects. Execution goes through `tool.invoke({args})`.

### `.invoke()` — present on `@tool` objects, absent on plain functions

This is the most visible execution difference between the two formats.

A LangChain `StructuredTool` (produced by `@tool`) carries a built-in `.invoke()` method:

```python
# TOOLS_ANNOTATED — StructuredTool
compute_trip_cost.invoke({"people": 4, "nights": 3, ...})   # ✅ works
compute_trip_cost(people=4, nights=3, ...)                   # ✅ also works (callable)
```

A plain Python function (stored in `TOOLS["function"]`) has no `.invoke()`:

```python
# TOOLS — plain function
fetch_place_fast.invoke({"place": "Goa"})    # ❌ AttributeError: 'function' has no attribute 'invoke'
fetch_place_fast(place="Goa")                # ✅ normal call
fetch_place_fast(**{"place": "Goa"})         # ✅ dict-unpack call (how RawLLM calls it)
```

**To mimic `.invoke()` behaviour for plain functions** — use this duck-type dispatch pattern,
which is exactly what `RawLLM` and `LangChainLLM._exec_tool()` already do internally:

```python
result = fn.invoke(args) if hasattr(fn, "invoke") else fn(**args)
```

This one line handles both formats: `StructuredTool` → `.invoke(dict)`;
plain function → `**dict` unpacking. Use it whenever you need a universal executor.

### Full comparison table

| Dimension | `TOOLS` (plain dict) | `TOOLS_ANNOTATED` (`@tool` / `StructuredTool`) |
|---|---|---|
| **Schema definition** | Manual — every field (`name`, `description`, `parameters`) written by hand | Automatic — `@tool` infers `name` from function name, `description` from docstring, schema from type annotations |
| **Schema drift risk** | High — if you rename a parameter, you must update the dict too | None — schema re-derives from the signature on every import |
| **Access style** | Dict keys: `t["name"]`, `t["parameters"]`, `t["function"]` | Object attributes: `t.name`, `t.args_schema`, `t.invoke()` |
| **Invoke plain function** | `t["function"](**args)` or `t["function"].invoke(args)` if it has `.invoke` | `t.invoke(args)` — always present |
| **Manual `.invoke()` mimic** | `fn.invoke(args) if hasattr(fn, "invoke") else fn(**args)` | Not needed — `.invoke()` is built in |
| **Wire format built by** | `RawLLM._openai_tool_defs()` — manual dict loop | `model.bind_tools(tools)` — LangChain handles it |
| **Tool map key** | `t["name"]` (dict key) | `t.name` (attribute) |
| **`tc["args"]` in ReAct loop** | N/A — `TOOLS` is not used in a LangChain ReAct loop | `tc["args"]` is a plain `dict` on every `AIMessage.tool_calls[i]` — LangChain normalises the model's JSON output into this structure regardless of whether you bound plain dicts or `StructuredTool` objects. It is **always present and always a dict** — not an attribute of the tool format |
| **`tc["name"]` in ReAct loop** | N/A — same reason | Same normalisation: LangChain always puts the called tool's name in `tc["name"]` (string). This is LangChain **output-side** data from `AIMessage.tool_calls`, not related to how the tool was registered |
| **`ReActAgent` compatible?** | ❌ — `__init__` does `{t.name: t for t in tools}`, which breaks on plain dicts | ✅ — natural fit |
| **Boilerplate** | High — explicit and educational | Low — idiomatic LangChain |

### Cross-compatibility — can both formats be used with both engines?

| Format | `RawLLM` | `LangChainLLM` | `ReActAgent` |
|---|---|---|---|
| `TOOLS` (plain dicts) | ✅ **native** — reads `t["name"]`/`t["function"]` directly | ⚠️ **partially** — `_build_model_from_llm_provider` checks `isinstance(t, dict)` and handles it, but `.invoke()` path is not available so execution falls back to `t["function"](**args)` | ❌ for `run_agent` / `run_agent_2` — `__init__` calls `t.name` (attribute), raises `TypeError` on a plain dict. ✅ for `run_trip_buddy_agent` — constructs its own `RawLLM(tools=TOOLS)` internally, bypasses `__init__` entirely |
| `TOOLS_ANNOTATED` (`@tool`) | ❌ — `RawLLM` reads `t["name"]` / `t["function"]` as dict keys; a `StructuredTool` has no `["name"]` key → `KeyError` | ✅ **native** — `bind_tools()` accepts `StructuredTool` natively, `.invoke()` available | ✅ **native** for `run_agent` / `run_agent_2` — `t.name` and `t.invoke()` both present. ✗ not used by `run_trip_buddy_agent` (it hardcodes `RawLLM + TOOLS`) |

**Reason `RawLLM` cannot accept `TOOLS_ANNOTATED`:**
`RawLLM` builds its schema loop with `t["name"]` (dict key access). A `StructuredTool` object
does not support `[]` indexing — it raises `KeyError` immediately. There is no duck-typing
fallback in `RawLLM`.

**Reason `LangChainLLM` accepts both (with a caveat):**
`LangChainLLM._build_model_from_llm_provider()` explicitly checks `isinstance(t, dict)` before
falling back to `hasattr(t, "name")`, so it builds a valid execute-map for either format.
However, `model.bind_tools()` itself only reliably handles `StructuredTool` objects — plain
dicts work because LangChain also accepts OpenAI-style tool dicts in `bind_tools`, but this
is an undocumented convenience, not a guarantee.

**Reason `ReActAgent` requires `TOOLS_ANNOTATED` only:**
`__init__` builds `self.tool_map = {t.name: t for t in tools}` — attribute access `.name`,
not dict key `["name"]`. Passing `TOOLS` raises `TypeError: 'dict' object is not subscriptable`
(or `AttributeError` depending on Python version). The fix would be
`t.name if hasattr(t, "name") else t["name"]`, but since `ReActAgent` is a pure LangChain
class (uses `ToolMessage`, `invoke_raw`, `bind_tools`), there is no value in making it accept
plain dicts — use `TOOLS_ANNOTATED`.

**Exception — `run_trip_buddy_agent` uses `RawLLM + TOOLS` directly (bypasses `__init__`):**
`run_trip_buddy_agent` constructs its own `RawLLM(tools=TOOLS)` inside the method body — it
does **not** use `self.llm` or `self.tool_map`. This means it is not subject to the
`{t.name: t}` constraint above. The plain-dict `TOOLS` list works here because `RawLLM` reads
`t["name"]` / `t["function"]` natively. It is a raw-SDK counterpart to `run_agent`, sharing
the same class only for logical grouping, not because it uses any `ReActAgent` infrastructure.

**`tc["args"]` and `tc["name"]` are output-side — format-independent:**
Both `tc["args"]` and `tc["name"]` come from `AIMessage.tool_calls[i]` — the LangChain
response object. LangChain normalises the model's raw JSON output into this structure on
**every** response, regardless of whether the tools were registered as plain dicts or
`StructuredTool` objects. This means:

```python
# Both of these produce the same tc["name"] / tc["args"] in the loop:
LangChainLLM(tools=TOOLS).invoke_raw(messages)           # plain dicts registered
LangChainLLM(tools=TOOLS_ANNOTATED).invoke_raw(messages) # StructuredTool objects registered

for tc in response.tool_calls:
    tc["name"]   # ← always a string, always present
    tc["args"]   # ← always a plain dict, already parsed from JSON
```

The confusion arises because `tc["args"]` looks like dict access — the same as `t["name"]`
in `TOOLS`. But they are completely different things:
- `t["name"]` → accessing a key on your *input* tool definition dict (before the LLM call)
- `tc["args"]` → accessing a key on the *output* `AIMessage.tool_calls` item (after the LLM call)

The output structure is owned by LangChain. The input structure is owned by you.

### Why keep both — not just one?

- **`TOOLS`** is the *explicit, educational* format: every field is hand-written and visible.
  It shows learners exactly what a tool schema looks like and how the model reads it.
  It is also the only format `RawLLM` accepts.

- **`TOOLS_ANNOTATED`** is the *idiomatic LangChain* format: schema is derived automatically
  from type annotations and docstrings. Less boilerplate, less chance of schema drift when the
  function signature changes. Used by `LangChainLLM` and `ReActAgent`.

Both wrap the **same underlying functions** (`fetch_place_fast`/`fetch_place_fast_2`,
`compute_trip_cost`) — only the envelope differs. The pairing exists deliberately so both
demo paths (`RawLLM` demos and `LangChainLLM`/`ReActAgent` demos) stay runnable with their
native format, while learners can compare the two side-by-side.

### Three methods inside `ReActAgent` — the full contrast

`ReActAgent` now contains three methods that illustrate the same multi-round capability
from three different angles:

| Method | Engine | Tools format | Loop mechanism | Input |
|---|---|---|---|---|
| `run_agent` | `LangChainLLM` (via `self.llm`) | `TOOLS_ANNOTATED` | **Manual** — `invoke_raw` → inspect `tool_calls` → append `ToolMessage` → loop | `user_question`, `system_prompt` |
| `run_agent_2` | `LangChainLLM` (via `self.llm`) | `TOOLS_ANNOTATED` | **Encapsulated** — delegates entire loop to `invoke_with_multiple_tools_in_agentic_react_loop` | `user_question`, `system_prompt` |
| `run_trip_buddy_agent` | `RawLLM` (constructed internally) | `TOOLS` (plain dicts) | **Encapsulated** — same `invoke_with_multiple_tools_in_agentic_react_loop`, but on `RawLLM` | `user_question_query` only (RAG retrieved internally) |

**What each contrast teaches:**

- `run_agent` vs `run_agent_2` — same `LangChainLLM + TOOLS_ANNOTATED` engine, same
  multi-round result, but `run_agent` **shows every step** (`invoke_raw → tool_calls → ToolMessage`),
  while `run_agent_2` **hides it** inside the wrapper method. Compare them to understand what
  `invoke_with_multiple_tools_in_agentic_react_loop` does internally.

- `run_agent_2` vs `run_trip_buddy_agent` — same encapsulated loop method
  (`invoke_with_multiple_tools_in_agentic_react_loop`), but different engines:
  `LangChainLLM + TOOLS_ANNOTATED` vs `RawLLM + TOOLS`. Same result, different SDK plumbing.
  Run both on the same question to see that the output is identical.

- `run_agent` vs `run_trip_buddy_agent` — the furthest-apart pair: manual vs encapsulated,
  LangChain vs raw SDK, `TOOLS_ANNOTATED` vs `TOOLS`. All three dimensions flip at once.

#### Why `run_agent_2` and `run_trip_buddy_agent` take different input shapes

Both call `invoke_with_multiple_tools_in_agentic_react_loop`, but they pass in **different
input types** — and that difference is not arbitrary.

`invoke_with_multiple_tools_in_agentic_react_loop` accepts multiple input shapes via an
internal coercion step (`_coerce_to_role_dicts` / `_coerce_to_lc_messages`):

| Input type | How the method handles it |
|---|---|
| `Prompt` | calls `.to_lc_messages()` → builds `[SystemMessage(...), HumanMessage(...)]` with role + task + rag_context + user_query all baked in |
| `list[BaseMessage]` | passed through directly — no transformation |

So **mechanically**, you *could* swap one for the other. But the right choice depends on
**who owns the prompt structure**:

**`run_agent_2` uses `list[BaseMessage]`** because the caller already passes a fully-formed
`system_prompt` string. There is no internal RAG retrieval, no task block, no structured
sections — just a system role and a user question. Two message objects is the complete input.

```python
# run_agent_2 — caller owns the full prompt; nothing to assemble internally
messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_question)]
result = self.llm.invoke_with_multiple_tools_in_agentic_react_loop(messages)
```

**`run_trip_buddy_agent` uses `Prompt`** because the method itself assembles the prompt
internally — it retrieves RAG context, constructs a multi-section task block, and combines
role + task + rag_context + user_query. `Prompt.to_lc_messages()` formats all four sections
into the correct `[SystemMessage, HumanMessage]` structure so the method does not have to
do string concatenation manually.

```python
# run_trip_buddy_agent — method owns the prompt; Prompt assembles the sections
result = RawLLM(tools=TOOLS).invoke_with_multiple_tools_in_agentic_react_loop(
    Prompt(
        role="You are Trip Buddy ...",
        task="1. Use fetch_destinations ...\n2. Use compute_trip_cost ...",
        rag_context=f"Travel notebook:\n{retrieved_context}",   # ← dynamically retrieved
        user_query=user_question_query,
    )
)
```

If you replaced the `Prompt` in `run_trip_buddy_agent` with
`[SystemMessage(content=system_prompt), HumanMessage(content=user_question_query)]`,
you would have to manually concatenate role + task + rag_context into `system_prompt` —
which is exactly what `Prompt.to_lc_messages()` does. You'd be re-implementing it by hand.

**Rule of thumb — when to use which:**

| Situation | Use |
|---|---|
| Caller owns the full `system_prompt` string; nothing to assemble inside | `list[BaseMessage]` |
| Method assembles the prompt internally (role + task + RAG context + user query) | `Prompt` |

**Why `run_agent_2` can't simply swap in a `Prompt` with `role=system_prompt`:**
Technically `Prompt(role=system_prompt, task="", rag_context="", user_query=user_question)`
would work — `Prompt` renders `role` as the system body. But it forces the caller to know
about `Prompt`'s internal fields (`task`, `rag_context`) just to pass empty strings for them,
which is unnecessary boilerplate when a plain message list is sufficient. Use `Prompt` only
when you have all four sections to fill.

**Why `run_trip_buddy_agent` can't simply use a message list:**
It could, but only by building the system message like this:

```python
SystemMessage(content=(
    "You are Trip Buddy...\n\n"
    "When the user asks about a trip:\n1. Use fetch_destinations...\n"
    f"Travel notebook:\n{retrieved_context}"
))
```

That is manual assembly of exactly what `Prompt` does — more fragile, harder to read, and
loses the named-field clarity that makes the prompt structure self-documenting.

**Why `run_trip_buddy_agent` lives in `ReActAgent` despite using `RawLLM + TOOLS`:**
It is grouped here for conceptual proximity — it is the raw-SDK counterpart to `run_agent`,
answering the question "what does the same multi-round loop look like without LangChain?"
It does **not** use `self.llm` or `self.tool_map` (which only work with `TOOLS_ANNOTATED`).
It constructs its own `RawLLM(tools=TOOLS)` inside the method body, so the `ReActAgent`
`__init__` constraint (attribute `.name`, `.invoke()`) does not apply to it.

---

## 12. References

- **OpenAI — Function Calling guide** (parallel function calling, `parallel_tool_calls`,
  iterative tool-call loop for dependencies):
  https://developers.openai.com/api/docs/guides/function-calling
- **LangChain — Tool calling** (models return a list of `tool_calls` on one `AIMessage`;
  execution and looping are the developer's responsibility):
  https://docs.langchain.com/oss/python/langchain/overview
- **In this repo:**
  - `sample_demo_my_trip_planner.py` → `demo_single_pass_limitation_using_langchain_llm()` / `demo_single_pass_limitation_using_raw_llm()` (Q1/Q2/Q3 single-pass; quiet-empty vs loud-crash)
  - `sample_demo_my_trip_planner.py` → `react_loop()` / `react_loop_langchain()` and the `*_v2` demos (the loop fix, hand-rolled then packaged)
  - `sample_demo_my_trip_planner.py` → `demo_prompt_template_chain_with_manual_tool_calling()` (v1: zero tool calls, Python computes)
  - `sample_demo_my_trip_planner.py` → `demo_prompt_template_chain_with_llm_implicit_tool_calling()` (v2: pre-resolve fetch, one grounded tool call)
  - `sample_demo_my_trip_planner.py` → `demo_prompt_template_chain_with_llm_implicit_tool_calling_and_with_manual_seq_pipeline_cascading()` (§10: two-stage cascade)
  - `gen_ai_core/llm/raw_llm.py` → `kwargs.pop("tools", None)` (why RawLLM crashes round 2)
  - `gen_ai_core/llm/langchain_llm.py` → `invoke_with_tools()` (single-pass; auto-detects
    LangChain `.invoke` vs plain-callable tools; accepts Prompt / ChatPromptTemplate / message
    list / str via `_coerce_to_lc_messages`) vs a real loop
