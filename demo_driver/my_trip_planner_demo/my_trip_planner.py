"""
Trip Planner demo — RawLLM + tool calling (single-pass).

The model receives two tools:
  1. lookup_place   — fetch destination prices (simulated DB)
  2. compute_trip_cost — arithmetic: rooms, stay share, food, total

Flow:
  User asks a natural-language trip question
  → model calls lookup_place to get prices
  → model calls compute_trip_cost with those prices
  → model writes a human-friendly summary

Run with:  uv run --active python demo_driver/my_trip_planner_demo/my_trip_planner.py
"""

from __future__ import annotations

import math

from gen_ai_core import Prompt, RawLLM
from gen_ai_core.llm.langchain_llm import LangChainLLM
from capability.demo_tools import compute_trip_cost
from capability.demo_tools import fetch_destinations, list_destinations # annotated tools
from local_demo_db.sqlite_demo_db_calls import fetch_place_fast, fetch_place_fast_2, list_destinations as list_destinations_unannotated
from config import banner, event_banner, step, prettify_in_table_display, single_line
import json
import time
from langchain_core.prompts import ChatPromptTemplate

# ---------------------------------------------------------------------------
# Unannotated Tool functions (plain Python — no @tool decorator needed for RawLLM) - requires manual tool description
# ---------------------------------------------------------------------------
# RawLLM tools are plain functions + a JSON Schema dict.
# The @tool decorator is only needed for LangChain / Strands agents.

DESTINATIONS = {
    "GOA":    {"trip_type": "Beach", "room_price_per_night": 3000, "travel_cost_per_person": 2800, "daily_spend_per_person": 1500},
    "COORG":  {"trip_type": "Hills", "room_price_per_night": 2800, "travel_cost_per_person": 1000, "daily_spend_per_person": 1100},
    "MANALI": {"trip_type": "Hills", "room_price_per_night": 2500, "travel_cost_per_person": 9000, "daily_spend_per_person": 1300},
}


def lookup_place(place: str) -> dict:
    """Look up a destination's prices."""
    record = DESTINATIONS.get(place.upper())
    if not record:
        return {"error": f"{place} not found. Available: {', '.join(DESTINATIONS)}"}
    return {"place": place.title(), **record}


# ---------------------------------------------------------------------------
# Tool definitions — JSON Schema that the model reads to decide what to call
# ---------------------------------------------------------------------------
# Each dict has:  name, description, parameters (JSON Schema), function (callable)

TOOLS = [
    # {
    #     "name": "lookup_place",
    #     "description": "Look up a destination's trip type and prices (room, travel, daily spend).",
    #     "parameters": {
    #         "type": "object",
    #         "properties": {
    #             "place": {"type": "string", "description": "Destination name, e.g. Goa, Coorg, Manali"},
    #         },
    #         "required": ["place"],
    #     },
    #     "function": lookup_place,
    # },
    {
        "name": "fetch_place",
        "description": (
            "Look up a destination's full details from the database: "
            "trip type, best months, stay name, room price, travel mode, "
            "travel cost, and daily spend per person."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "place": {"type": "string", "description": "Destination name or ID, e.g. Goa, COORG, Manali"},
            },
            "required": ["place"],
        },
        "function": fetch_place_fast,
    },
    {
        "name": "compute_trip_cost",
        "description": (
            "Compute rooms needed, stay share, food & fun, and total cost per person. "
            "One room fits 2 people. Optionally checks against a budget."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "travel_cost_per_person": {"type": "number"},
                "room_price_per_night":   {"type": "number"},
                "daily_spend_per_person": {"type": "number"},
                "people":                 {"type": "integer", "description": "Number of friends"},
                "nights":                 {"type": "integer"},
                "budget_per_person":      {"type": ["number", "null"], "description": "Optional budget cap per person"},
            },
            "required": ["travel_cost_per_person", "room_price_per_night", "daily_spend_per_person", "people", "nights"],
        },
        "function": compute_trip_cost,
    },
    {
        "name": "list_destinations",
        "description": "Return all destinations in the database as a list of dicts (place_id, name, trip_type, best_months).",
        "parameters": {
            "type": "object",
            "properties": {},   # no parameters — takes no arguments
            "required": [],
        },
        "function": list_destinations_unannotated,
    },
]

# using annotated already using @tools which does not require custom json explicit description like above unlike class member constant TOOLS
TOOLS_ANNOTATED = [fetch_destinations, list_destinations, compute_trip_cost]

# name → tool dict for schema lookup; name → function for execution
TOOLS_MAP = {t["name"]: t for t in TOOLS}
TOOL_FN_MAP = {t["name"]: t["function"] for t in TOOLS}


# ===========================================================================
# Demo 2 — Illustrating the single-pass limitation of RawLLM tool calling
# ===========================================================================

#
# WHY THIS BREAKS:
#   RawLLM.generate_response_content() uses a single-pass pattern:
#     1. First API call  — tools available  → model returns tool_calls
#     2. Execute tools, append results as role:"tool" messages
#     3. Second API call — tools REMOVED (kwargs.pop("tools", None))
#        → the model MUST reply with plain text, it cannot call more tools.
#
#   This works fine when one round of tool calls gets everything the model
#   needs (e.g., "How much is Goa?" → one fetch_place call).
#
#   It breaks when the model needs MULTIPLE sequential rounds:
#     "Compare Coorg vs Manali" → model calls fetch_place("Coorg") first,
#     gets results back, then wants to call fetch_place("Manali") — but
#     tools have been removed so the API rejects the second call with:
#       400 - "Tool choice is none, but model called a tool"
#
# WHERE IN THE CODE:
#   gen_ai_core/llm/raw_llm.py → _gen_openai_compatible():
#     Line 275:  kwargs.pop("tools", None)   ← tools removed before 2nd call
#   Same pattern in _gen_anthropic() and _gen_gemini().
#
# TAKEAWAY:
#   Single-pass is simple and cheap (exactly 2 API calls), but it cannot
#   handle multi-step reasoning where the model's next tool call depends on
#   a previous tool call's result.

def demo_my_trip_cost_breakdown_using_lc_llm_with_no_tools_call_but_passing_tool_results_manually() -> None:
    event_banner("TRIP EXPENSE COST EXPLAINER::=== LLM with No In-Built Tool Calling Capability: Pass Manual Tool Calling Calculated Results for Single Pass No Loop Interaction")
    # NOTE: .chain() returns a LangChain pipe (RunnableSequence) → only .invoke() works, NOT .invoke_with_tools().
    # To call tools, skip .chain() and use lc.invoke_with_tools(prompt, variables) directly.
    cost_breakdown_ans_response = LangChainLLM(
                                                # provider="ollama", model="llama3.1:8b"
                                            ).chain(
                                                        ChatPromptTemplate.from_messages(
                                                            [
                                                                ("system", Prompt(
                                                                                    role = "a trip planner for a group of friends",
                                                                                    context = (
                                                                                                "The numbers below were calculated by a trusted tool.\n"
                                                                                                "Trip: {name} ({trip_type}), best months {best_months}."
                                                                                            ),
                                                                                    task = (
                                                                                            "Explain the cost breakdown in simple words.\n"
                                                                                            "End with: COST_PER_PERSON: ₹{total_per_person}"
                                                                                        ),
                                                                                    constraints=[
                                                                                        "Do NOT recalculate the numbers — use the tool results as-is.",
                                                                                        "Keep the explanation under 100 words.",
                                                                                    ],
                                                                                ).get_base_system_prompt()
                                                                ),
                                                                ("human",  (
                                                                            "Group: {people} friends, {nights} nights at {stay_name}\n"
                                                                            "Place: {place}\n\n"

                                                                            "Travel: {travel_mode}, ₹{travel_cost_per_person} per person\n"
                                                                            # passing tools results after manual invocation and manual augmenting tool results
                                                                            "Tool results:\n"
                                                                            "  Rooms needed     : {rooms_needed}\n"
                                                                            "  Stay share       : ₹{stay_share}\n"
                                                                            "  Food and fun     : ₹{food_and_fun}\n"
                                                                            "  Daily spend per person: ₹{daily_spend_per_person}\n"
                                                                            "  Total per person : ₹{total_per_person}"
                                                                            )
                                                                ),
                                                            ]
                                                        )
                                                ).invoke( # actual data value payload passing to placeholders via .invoke()
                                                    {
                                                        # dynamic var data fed into sys prompt
                                                        "name": "Goa Beach Trip",
                                                        "trip_type": "beach",
                                                        "best_months": "Oct–Feb",

                                                        # dynamic var data fed into user prompt
                                                        "place": "Goa",
                                                        "people": 5,
                                                        "nights": 3,
                                                        "stay_name": "Seaside Hostel",
                                                        "travel_mode": "train",

                                                        # manually supplying the tool calculation breakup result as well
                                                        "rooms_needed": 2,
                                                        "stay_share": 900,
                                                        "food_and_fun": 2000,
                                                        "daily_spend_per_person": 1500,
                                                        "travel_cost_per_person": 1200,
                                                        "total_per_person": 4100, # 1200 + 900/2 + 2000/2 + 1500
                                                    }
                                                )
    print(f"[Chain][Trip Planner]\n{cost_breakdown_ans_response[:500]}")

    print("\n\n")

def demo_my_trip_cost_breakdown_using_lc_llm_with_no_tools_call_but_using_own_decision_intelligence() -> None:
    event_banner("TRIP EXPENSE COST EXPLAINER::=== LLM with No In-Built Tool Calling Capability: NO Manual Tool Calling For Calculation: Use Non-Deterministic LLM Decision Making Intelligence & Judgement for Calculation")
    test_cases = [
        {"name": "Goa Beach Trip", "trip_type": "Beach", "best_months": "Oct–Feb",  "place": "Goa",    "people": 4, "nights": 3, "stay_name": "Seaside Hostel",       "travel_mode": "train", "room_price_per_night": 3000, "travel_cost_per_person": 2800, "daily_spend_per_person": 1500},
        {"name": "Manali Trip",    "trip_type": "Hills", "best_months": "Mar-June", "place": "Manali", "people": 3, "nights": 4, "stay_name": "Old Manali Cafe Stay", "travel_mode": "train", "room_price_per_night": 2500, "travel_cost_per_person": 9000, "daily_spend_per_person": 1300},
    ]
    cost_breakdown_ans_response = LangChainLLM(
        # provider="ollama", model="llama3.1:8b"
                                            ).chain(
                                                ChatPromptTemplate.from_messages(
                                                    [
                                                        ("system", Prompt(
                                                                                role = "a trip planner for a group of friends",
                                                                                context = (
                                                                                    "Trip: {name} ({trip_type}), best months {best_months}."
                                                                                    "Rules:\n"
                                                                                    "   Rooms needed     = people / 2, rounded UP (one room fits 2 people)\n"
                                                                                    "   Stay share       = rooms needed * room price per night * nights / people\n"
                                                                                    "   Food and fun     = daily spend per person * nights\n"
                                                                                    "   Cost per person  = travel cost + stay share + food and fun\n"
                                                                                ),
                                                                                task = (
                                                                                    "Explain the cost breakdown in simple words.\n"
                                                                                    "End your response with exactly: COST_PER_PERSON: ₹<number>"
                                                                                ),
                                                                                constraints=[
                                                                                    "calculate the numbers following STRICTLY the given context rules",
                                                                                    "Keep the explanation under 100 words.",
                                                                                ],
                                                                            ).get_base_system_prompt()
                                                        ),
                                                        ("human", (
                                                                    "Group: {people} friends, {nights} nights at {stay_name}\n"
                                                                    "Travel: {travel_mode}, ₹{travel_cost_per_person} per person\n"
                                                                    "Place: {place}\n\n"

                                                                    # instead of tool calculated manual results passing,
                                                                    # passing the input figures for calculation
                                                                    "Room price per night: ₹{room_price_per_night}\n"
                                                                    "Travel cost per person (return): ₹{travel_cost_per_person}\n"
                                                                    "Daily spend per person: ₹{daily_spend_per_person}"
                                                                )
                                                        ),
                                                    ]
                                                )
                                            ).invoke( # actual data value payload passing to placeholders via .invoke()
                                                {
                                                    # dynamic var data fed into sys prompt
                                                    "name": "Goa Beach Trip", # test_case[name]
                                                    "trip_type": "beach", # test_case[trip_type]
                                                    "best_months": "Oct–Feb", # test_case[best_months]

                                                    # dynamic var data fed into user prompt
                                                    "place": "Goa", # test_case[place]
                                                    "people": 4, # test_case[people]
                                                    "nights": 3, # test_case[nights]
                                                    "stay_name": "Seaside Hostel", # test_case[stay_name]
                                                    "travel_mode": "train", # test_case[travel_mode]

                                                    # calculation input data to variables
                                                    "room_price_per_night": 3000,   # test_case[travel_mode]
                                                    "travel_cost_per_person": 2800, # test_case[travel_cost_per_person]
                                                    "daily_spend_per_person": 1500  # test_case[daily_spend_per_person]
                                                }
                                            )
    print(f"[Chain][Trip Planner]\n{cost_breakdown_ans_response[:500]}")

    print("\n\n")

def demo_my_trip_budget_decision_analysis_using_lc_llm_with_no_tools_call_but_passing_tool_results_manually_plus_own_intelligence_calculation() -> None:
    event_banner("TRIP BUDGET ADJUSTMENT DECISION MAKER::=== LLM with No In-Built Tool Calling Capability: BOTH Manual Tool Calling For Partial Calculation + Use Non-Deterministic LLM Decision Making Intelligence & Judgement for Remaining Calculation")
    # NOTE: .chain() returns a LangChain pipe (RunnableSequence) → only .invoke() works, NOT .invoke_with_tools().
    # To call tools, skip .chain() and use lc.invoke_with_tools(prompt, variables) directly.
    cost_breakdown_ans_response = LangChainLLM(
                                                    # provider="ollama", model="llama3.1:8b"
                                                ).chain(
                                                        ChatPromptTemplate.from_messages(
                                                            [
                                                                ("system", Prompt(
                                                                                    role = "the group's money-minded friend",
                                                                                    context = (
                                                                                                "Money left per person = budget - total cost per person."
                                                                                            ),
                                                                                    task = (
                                                                                                "Say clearly: GO (within budget) or NOT YET (over budget).\n"
                                                                                                "If over budget, suggest one simple change "
                                                                                                "(fewer nights, cheaper place, or more friends)."
                                                                                            ),
                                                                                    output_format="One word verdict (GO / NOT YET), then one sentence explanation.",
                                                                                    constraints=[
                                                                                        "Never encourage overspending.",
                                                                                        "Keep the suggestion practical and specific.",
                                                                                    ],
                                                                                ).get_base_system_prompt()
                                                                ),
                                                                ("human",  (
                                                                                "Trip: {name} | Budget per person: ₹{budget_per_person}\n\n"
                                                                                "Cost breakdown:\n{breakdown}"
                                                                            )
                                                                ),
                                                            ]
                                                        )
                                                ).invoke(
                                                            {
                                                                "name": "Goa Beach Trip",
                                                                "budget_per_person": 5000,
                                                                "breakdown": (
                                                                    "  Travel : ₹1200\n"
                                                                    "  Stay   : ₹900\n"
                                                                    "  Food   : ₹2000\n"
                                                                    "  Total  : ₹4100"
                                                                ),
                                                            }
                                                        )
    print(f"[Chain][Trip Planner]\n{cost_breakdown_ans_response[:500]}")

    print("\n\n")

def demo_my_trip_advising_based_on_grounded_external_knowledge_base_instead_of_own_knowledge() -> None:
    from demo_driver.demo_rag_concepts.demo_rag import index_sample_trip_knowledge_base_src_doc_into_vector_db, top_k_retrieve_trip_chunk_from_vector_db
    index_sample_trip_knowledge_base_src_doc_into_vector_db()
    queries = [
        "Where should I go to see the sea in winter?",
        "Is it safe to go to the mountains in the rainy season?",
        "How do we split hotel rooms between friends?",
        "how do we split the cost?"
    ]
    question_query = ("Place: {place} ({trip_type}) | Month: {month}\n"
                      "Friends: {people} | Nights: {nights} | Budget per person: ₹{budget_per_person}\n"
                      f"{queries[3]}")

    retrieved_context = "\n\n".join(f"[S{r}] {chunk}" for r, chunk in enumerate(top_k_retrieve_trip_chunk_from_vector_db(question_query, where={"topic": "money"}), start=1))
    ans_response = LangChainLLM(
                                    # provider="ollama", model="llama3.1:8b"
                                ).chain(

                                            ChatPromptTemplate.from_messages(
                                                [
                                                    ("system", Prompt(
                                                                        role = "a trip planner for a group of friends. Give advice on this trip plan.",
                                                                        task = (
                                                                            "Answer the question using ONLY the sources below.\n"
                                                                            "Cite sources like [S1].\n"
                                                                            "If the answer is not in the sources, say you don't know."
                                                                        ),
                                                                        rag_context=f"If the answer is not in the given context, say you don't know.\n Relevant travel tips: Context:\n{retrieved_context}",
                                                                    ).get_base_system_prompt()
                                                     ),
                                                    ("human",

                                                     ("Place: {place} ({trip_type}) | Month: {month}\n"
                                                      "Friends: {people} | Nights: {nights} | Budget per person: ₹{budget_per_person}\n"
                                                      f"{question_query}")

                                                     )
                                                ]
                                            )
                                ).invoke(
                                            {
                                                "place":             "Manali",
                                                "trip_type":         "Hills",
                                                "month":             "July",
                                                "people":            3,
                                                "nights":            4,
                                                "budget_per_person": 20000
                                            }
                                )


    print(f"[Chain][Doc Grounded Trip Advisor]\nFor User Query {queries[3]}, LLM responded with: \n{ans_response[:500]}")

    print("\n\n")

# single pass interaction using tools
def demo_single_pass_limitation_using_langchain_llm() -> None:
    """Same single-pass limitation demo, driven entirely by LangChainLLM.

    Q1 & Q2 work (single destination → one tool round).
    Q3 (compare two destinations → needs two rounds) does NOT crash like RawLLM
    — LangChain never pops the tools — but invoke_with_tools runs only ONE round,
    so the answer comes back empty / partial. Same single-pass limit, quieter
    face. (The RawLLM twin crashes loudly; see demo_single_pass_limitation_using_raw_llm.)
    """
    print("\n" + "=" * 70)
    print("  DEMO: Single-pass limitation (LangChainLLM.invoke_with_tools)")
    print("=" * 70)

    lc = LangChainLLM(tools=TOOLS)
    print(f"[Trip Planner] Tools registered: {list(TOOLS_MAP)}\n")
    prompt_role = "a helpful trip cost planner for a group of friends"

    # --- Question 1: single destination ---
    # Works — one destination, one round of tool calls
    q1 = "How much will a 3-night Goa trip cost for 5 friends?"
    print(f"\n[OK] Q1: {q1}")
    r1 = lc.invoke_with_tools(Prompt(role=prompt_role, user_query=q1))
    if r1["tool_calls"]:
        print(f'     Tools used: {[tc["name"] for tc in r1["tool_calls"]]}')
    print(f'     A: {r1["text"][:200]}...')
    # NOTE: invoke_with_tools returns a dict — no latency/token stats like RawLLM's LLMResult.

    # --- Question 2: budget check ---
    # Works — budget check, still one destination → one round of tool calls
    q2 = "We have a budget of ₹8000 per person. Can 4 friends afford a 2-night trip to Manali?"
    print(f"\n[OK] Q2: {q2}")
    r2 = lc.invoke_with_tools(Prompt(role=prompt_role, user_query=q2))
    if r2["tool_calls"]:
        print(f'     Tools used: {[tc["name"] for tc in r2["tool_calls"]]}')
    print(f'     A: {r2["text"][:200]}...')

    # --- Question 3: compare two destinations ---
    # No crash (LangChain keeps tools bound), but single-pass runs ONE round,
    # so the comparison is empty / partial — the quiet twin of RawLLM's 400 crash.
    q3 = "Compare Coorg vs Manali for 6 friends, 4 nights. Which is cheaper?"
    print(f"\n[FAIL] Q3: {q3}")
    r3 = lc.invoke_with_tools(Prompt(role=prompt_role, user_query=q3))
    if r3["tool_calls"]:
        print(f'       Tools used: {[tc["name"] for tc in r3["tool_calls"]]}')
    print(f'       A: {r3["text"][:200] or "(empty — only one tool round ran)"}...')
    print("       ^ No crash like RawLLM, but single-pass ran one round, so the")
    print("         comparison is incomplete / empty — the quieter failure mode.")

    print("\n" + "-" * 70)
    print("  Single-pass cannot handle questions needing multiple tool rounds.")
    print("  Fix: lc.invoke_with_multiple_tools_in_agentic_react_loop(...) keeps")
    print("  tools available every round (see react_loop_langchain / demo_react_loop_langchain).")
    print("-" * 70 + "\n")

# single pass interaction using tools
def demo_single_pass_limitation_using_raw_llm() -> None:
    """Same single-pass limitation demo, but driven entirely by RawLLM.

    Q1 & Q2 work (single destination → one tool round).
    Q3 crashes (compare two destinations → needs two rounds): on the 2nd API
    call RawLLM removes the tools (kwargs.pop("tools")), so a further tool call
    is rejected with 400 - "Tool choice is none, but model called a tool".
    """
    print("\n" + "=" * 70)
    print("  DEMO: Single-pass limitation (RawLLM — raw provider SDK)")
    print("=" * 70)

    llm = RawLLM(tools=TOOLS)
    print(f"\n[Trip Planner] {llm}")
    print(f"[Trip Planner] Tools registered: {list(TOOLS_MAP)}\n")
    prompt_role = "a helpful trip cost planner for a group of friends"

    # --- Question 1: single destination ---
    # Works — one destination, one round of tool calls
    q1 = "How much will a 3-night Goa trip cost for 5 friends?"
    print(f"\n[OK] Q1: {q1}")
    r1 = llm.generate_response_content(Prompt(role=prompt_role, user_query=q1))
    if r1.tool_calls:
        print(f"     Tools used: {[tc['name'] for tc in r1.tool_calls]}")
    print(f"     A: {r1.text[:200]}...")
    print(f"     ({r1.latency_ms:.0f} ms, {r1.input_tokens} in / {r1.output_tokens} out)")

    # --- Question 2: budget check ---
    # Works — budget check, still one destination → one round of tool calls
    q2 = "We have a budget of ₹8000 per person. Can 4 friends afford a 2-night trip to Manali?"
    print(f"\n[OK] Q2: {q2}")
    r2 = llm.generate_response_content(Prompt(role=prompt_role, user_query=q2))
    if r2.tool_calls:
        print(f"     Tools used: {[tc['name'] for tc in r2.tool_calls]}")
    print(f"     A: {r2.text[:200]}...")
    print(f"     ({r2.latency_ms:.0f} ms, {r2.input_tokens} in / {r2.output_tokens} out)")

    # --- Question 3: compare two destinations ---
    # Crashes — two destinations, model needs two separate fetch_place rounds
    q3 = "Compare Coorg vs Manali for 6 friends, 4 nights. Which is cheaper?"
    print(f"\n[FAIL] Q3: {q3}")
    try:
        r3 = llm.generate_response_content(Prompt(role=prompt_role, user_query=q3))
        if r3.tool_calls:
            print(f"       Tools used: {[tc['name'] for tc in r3.tool_calls]}")
        print(f"       A: {r3.text[:200]}...")
        print(f"       ({r3.latency_ms:.0f} ms, {r3.input_tokens} in / {r3.output_tokens} out)")
    except Exception as e:
        # Expected: 400 - "Tool choice is none, but model called a tool"
        print(f"       CRASHED as expected: {type(e).__name__}: {e}")

    print("\n" + "-" * 70)
    print("  Single-pass cannot handle questions needing multiple tool rounds.")
    print("  Fix: llm.invoke_with_multiple_tools_in_agentic_react_loop(...) keeps")
    print("  tools available every round (see react_loop / demo_react_loop).")
    print("-" * 70 + "\n")


# ===========================================================================
# Demo 3 — Manual ReAct loop for RawLLM (multi-turn tool calling)
# ===========================================================================
#
# WHAT IS A ReAct LOOP?
#   ReAct = Reasoning + Acting.  The model alternates between:
#     - Reasoning: "I need to look up Coorg first, then Manali"
#     - Acting:    calls fetch_place("Coorg"), receives result
#     - Reasoning: "Now I have Coorg's data, let me get Manali"
#     - Acting:    calls fetch_place("Manali"), receives result
#     - Final:     produces a text answer (no more tool calls)
#
#   The loop keeps tools available on every turn and only stops when:
#     a. The model replies with plain text (no tool_calls) → done
#     b. max_iterations reached → safety exit to prevent infinite loops
#
# REFERENCE: gen_ai_core/agents/simple_react_agent.py
#   That file does the same loop but via LangChain's abstractions:
#     - LangChainLLM wraps the model with .bind_tools()
#     - response.tool_calls gives structured calls
#     - ToolMessage feeds results back
#     - Loop until no tool_calls or max_steps reached
#
#   Below we replicate that pattern using the raw OpenAI SDK directly,
#   so you can see every message and API call with no framework magic.
#
# COST TRADE-OFF:
#   Single-pass: exactly 2 API calls (cheap, but limited)
#   ReAct loop:  2 + 2N API calls in the worst case (N = tool rounds)
#   In practice, most questions need 1–3 rounds, so 2–8 API calls.
#
# PERFORMANCE NOTE ON fetch_place_2 AND THREAD LOCKS:
#   Q: "If fetch_place_2 is slow on repeated calls, is it the thread lock?"
#   A: No. The lock (threading.Lock) takes ~microseconds to acquire/release.
#      The real bottleneck is connect_to_database() creating a NEW SQLite
#      connection on every call. Two fixes:
#
#      1. REUSE THE CONNECTION (the big win):
#         Create the DB once and pass it in, or use a module-level singleton.
#         This is what InventoryTools does in capability/demo_tools.py:
#         connect once in __init__, share self.db across all tool methods.
#
#      2. async/await (helps with LLM API calls, NOT with the DB lock):
#         The slow part of a ReAct loop is waiting for the LLM API response
#         (~1–3 seconds per round-trip). async lets you do other work while
#         waiting for the API, but it doesn't help the DB lock (which is
#         held for ~0.1 ms). In production:
#           - Keep the thread lock (or switch to asyncio.Lock for async code)
#           - Make the LLM API calls async (aiohttp / httpx)
#           - Reuse the DB connection (the actual fix for DB slowness)
#
#      3. NEVER remove the thread lock in production. Without it, two
#         concurrent tool calls can corrupt the SQLite connection or read
#         partial writes. The lock is cheap — removing it saves microseconds
#         but risks data corruption.



def _execute_tool(name: str, arguments: dict) -> str:
    """Run a tool function and return its result as a JSON string."""
    fn = TOOL_FN_MAP.get(name)
    if fn is None:
        return json.dumps({"error": f"Unknown tool: {name}"})
    # LangChain @tool objects (StructuredTool) aren't plain-callable — call
    # them with .invoke({args}). Plain Python functions take kwargs directly.
    result = fn.invoke(arguments) if hasattr(fn, "invoke") else fn(**arguments)
    return result if isinstance(result, str) else json.dumps(result)


def _openai_tool_defs() -> list[dict]:
    """Convert TOOLS into the OpenAI function-calling schema."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["parameters"],
            },
        }
        for t in TOOLS
    ]


def react_loop(
    llm: RawLLM,
    prompt: Prompt,
    *,
    max_iterations: int = 5,
) -> dict:
    """Manual ReAct loop using the raw OpenAI-compatible SDK client.

    Mirrors the pattern in gen_ai_core/agents/simple_react_agent.py:
      - simple_react_agent uses LangChain's .invoke() + ToolMessage
      - This function uses openai.ChatCompletion.create() directly

    The loop:
      1. Send messages + tools to the API
      2. If model returns tool_calls → execute them, append results, go to 1
      3. If model returns plain text → done
      4. If max_iterations reached  → safety exit

    Returns a dict with: text, tool_calls_log, iterations, latency_ms
    """
    t0 = time.perf_counter()
    messages = prompt.to_role_dicts()
    tool_defs = _openai_tool_defs()
    tool_calls_log: list[dict] = []

    for iteration in range(1, max_iterations + 1):
        # Every call includes tools — the model can always request more
        resp = llm._client.chat.completions.create(
            model=llm._model,
            messages=messages,
            tools=tool_defs,
            temperature=llm._llm_temperature,
            max_tokens=llm._max_tokens,
        )
        msg = resp.choices[0].message

        # --- No tool calls? Model is done reasoning → return final text ---
        if not msg.tool_calls:
            return {
                "text": (msg.content or "").strip(),
                "tool_calls": tool_calls_log,
                "iterations": iteration,
                "latency_ms": (time.perf_counter() - t0) * 1000,
            }

        # --- Model wants to call tools → execute and feed results back ---
        # Build the assistant message with tool_calls (must include it so
        # the API knows which tool_call_ids the upcoming tool results match)
        assistant_msg: dict = {"role": "assistant", "content": msg.content or ""}
        assistant_msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in msg.tool_calls
        ]
        messages.append(assistant_msg)

        for tc in msg.tool_calls:
            fn_name = tc.function.name
            fn_args = json.loads(tc.function.arguments)
            result = _execute_tool(fn_name, fn_args)
            tool_calls_log.append({"name": fn_name, "args": fn_args, "result": result})
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })
            print(f"    [ReAct round {iteration}] {fn_name}({fn_args}) → {result[:120]}...")

        # Loop continues — next iteration sends updated messages WITH tools

    # Safety exit — model kept calling tools beyond max_iterations
    return {
        "text": "Stopped: too many tool-call rounds without a final answer.",
        "tool_calls": tool_calls_log,
        "iterations": max_iterations,
        "latency_ms": (time.perf_counter() - t0) * 1000,
    }


def demo_react_loop() -> None:
    """Show the ReAct loop solving the multi-lookup question that single-pass cannot.

    Compare with simple_react_agent.py (LangChain ReAct):
      ┌──────────────────────────┬──────────────────────────────────────┐
      │ simple_react_agent.py    │ react_loop() here                    │
      ├──────────────────────────┼──────────────────────────────────────┤
      │ LangChainLLM + .invoke() │ RawLLM._client (raw OpenAI SDK)     │
      │ response.tool_calls      │ msg.tool_calls (same structure)      │
      │ ToolMessage(content=...) │ {"role":"tool", "content":...}       │
      │ max_steps guard          │ max_iterations guard                 │
      │ tools stay bound always  │ tools in every kwargs (never popped) │
      └──────────────────────────┴──────────────────────────────────────┘
    """
    print("\n" + "=" * 70)
    print("  DEMO: ReAct loop (manual multi-turn tool calling with RawLLM)")
    print("=" * 70)

    llm = RawLLM(tools=TOOLS)
    prompt_role = "a helpful trip cost planner for a group of friends"

    # The question that crashed single-pass — now works with the loop
    q3 = "Compare Coorg vs Manali for 6 friends, 4 nights. Which is cheaper per person?"
    print(f"\nQ: {q3}")

    result = react_loop(
        llm,
        Prompt(role=prompt_role, user_query=q3),
        max_iterations=5,
    )

    print(f"\nA: {result['text']}")
    print(f"   Tools used: {[tc['name'] for tc in result['tool_calls']]}")
    print(f"   ReAct iterations: {result['iterations']}")
    print(f"   Total latency: {result['latency_ms']:.0f} ms")

    print("\n" + "-" * 70)
    print("  The ReAct loop kept tools available on every round, so the model")
    print("  could call fetch_place('Coorg'), get results, then call")
    print("  fetch_place('Manali') in the next round — no crash.")
    print("-" * 70 + "\n")


def demo_react_loop_v2() -> None:
    """Same as demo_react_loop, but the loop lives INSIDE RawLLM.

    demo_react_loop() wires the loop by hand (the standalone react_loop() harness).
    v2 just calls RawLLM.invoke_with_multiple_tools_in_agentic_react_loop() — the
    identical loop, now packaged on the class. Same result, far less demo code.
    """
    print("\n" + "=" * 70)
    print("  DEMO: ReAct loop via RawLLM.invoke_with_multiple_tools_in_agentic_react_loop")
    print("=" * 70)

    llm = RawLLM(tools=TOOLS)
    prompt_role = "a helpful trip cost planner for a group of friends"
    q3 = "Compare Coorg vs Manali for 6 friends, 4 nights. Which is cheaper per person?"
    print(f"\nQ: {q3}")

    # The class method keeps tools bound every round — no manual harness needed.
    result = llm.invoke_with_multiple_tools_in_agentic_react_loop(
        Prompt(role=prompt_role, user_query=q3),
        max_iterations=5,
    )

    print(f"\nA: {result['text']}")
    print(f"   Tools used: {[tc['name'] for tc in result['tool_calls']]}")
    print(f"   ReAct iterations: {result['iterations']}")
    print(f"   Total latency: {result['latency_ms']:.0f} ms")

    print("\n" + "-" * 70)
    print("  Same multi-round result as demo_react_loop, but the loop is reused")
    print("  from RawLLM — the demo no longer hand-rolls react_loop().")
    print("-" * 70 + "\n")


# ===========================================================================
# Demo 4 — Same ReAct loop, but with LangChain instead of raw SDK
# ===========================================================================
#
# WHAT'S REUSED (loose coupling):
#   _execute_tool()      — same function dispatch, same TOOL_FN_MAP
#   _openai_tool_defs()  — same schema; LangChain's .bind_tools() accepts it
#   Prompt.to_lc_messages() — Prompt already knows how to emit LangChain msgs
#
# WHAT CHANGES (only the LLM call + message types):
#   Raw SDK                              LangChain
#   ────────────────────────────         ────────────────────────────
#   llm._client.chat.completions.create  model.invoke(messages)
#   {"role":"tool", "content":...}       ToolMessage(content=...)
#   json.loads(tc.function.arguments)    tc["args"]  (already parsed)
#   msg.tool_calls[i].id                 tc["id"]

def react_loop_langchain(
    model,
    prompt: Prompt,
    *,
    max_iterations: int = 5,
) -> dict:
    """ReAct loop using a LangChain ChatModel (with tools already bound).

    Reuses _execute_tool() and TOOL_FN_MAP — only the message format differs.
    Compare with react_loop() above which uses the raw OpenAI SDK.
    """
    from langchain_core.messages import ToolMessage

    t0 = time.perf_counter()
    messages = prompt.to_lc_messages()
    tool_calls_log: list[dict] = []

    for iteration in range(1, max_iterations + 1):
        response = model.invoke(messages)
        messages.append(response)

        if not getattr(response, "tool_calls", None):
            text = getattr(response, "text", None) or response.content
            return {
                "text": (text or "").strip(),
                "tool_calls": tool_calls_log,
                "iterations": iteration,
                "latency_ms": (time.perf_counter() - t0) * 1000,
            }

        for tc in response.tool_calls:
            result = _execute_tool(tc["name"], tc["args"])
            tool_calls_log.append({"name": tc["name"], "args": tc["args"], "result": result})
            messages.append(ToolMessage(content=result, tool_call_id=tc["id"]))
            print(f"    [LC ReAct round {iteration}] {tc['name']}({tc['args']}) → {result[:120]}...")

    return {
        "text": "Stopped: too many tool-call rounds without a final answer.",
        "tool_calls": tool_calls_log,
        "iterations": max_iterations,
        "latency_ms": (time.perf_counter() - t0) * 1000,
    }


def demo_react_loop_langchain() -> None:
    """Same multi-lookup demo but driven by LangChain instead of raw SDK.

    Shows that the loop logic is identical — only the LLM call + message
    types change. _execute_tool, TOOL_FN_MAP, Prompt are all reused.
    """
    from gen_ai_core.llm.langchain_llm import LangChainLLM

    print("\n" + "=" * 70)
    print("  DEMO: ReAct loop (LangChain — same tools, same _execute_tool)")
    print("=" * 70)

    # .bind_tools() accepts OpenAI-format tool defs — reuse _openai_tool_defs()
    lc = LangChainLLM()
    model = lc._llm.bind_tools(_openai_tool_defs())

    prompt_role = "a helpful trip cost planner for a group of friends"
    q3 = "Compare Coorg vs Manali for 6 friends, 4 nights. Which is cheaper per person?"
    print(f"\nQ: {q3}")

    result = react_loop_langchain(
        model,
        Prompt(role=prompt_role, user_query=q3),
        max_iterations=5,
    )

    print(f"\nA: {result['text']}")
    print(f"   Tools used: {[tc['name'] for tc in result['tool_calls']]}")
    print(f"   ReAct iterations: {result['iterations']}")
    print(f"   Total latency: {result['latency_ms']:.0f} ms")

    print("\n" + "-" * 70)
    print("  Same result as react_loop (raw SDK), but using LangChain types.")
    print("  The tool functions and dispatch (_execute_tool) are shared.")
    print("-" * 70 + "\n")

"""
====================================================
  LLM with No In-Built Tool Calling Capability
====================================================

======================================================================
  DEMO: ReAct loop via LangChainLLM.invoke_with_multiple_tools_in_agentic_react_loop
======================================================================

Q: Compare Coorg vs Manali for 6 friends, 4 nights. Which is cheaper per person?
Langchain Wrapper SDK: provider=groq  model=openai/gpt-oss-120b
    [LC ReAct round 1] fetch_place({'place': 'COORG'}) → {"place_id": "COORG", "name": "Coorg", "trip_type": "Hills", "state": "Karnataka", "best_months": "Oct\u2013Jun", "stay_...
    [LC ReAct round 2] fetch_place({'place': 'MANALI'}) → {"place_id": "MANALI", "name": "Manali", "trip_type": "Hills", "state": "Himachal Pradesh", "best_months": "Mar\u2013Jun...
    [LC ReAct round 3] compute_trip_cost({'daily_spend_per_person': 1100, 'nights': 4, 'people': 6, 'room_price_per_night': 2800, 'travel_cost_per_person': 1000}) → {"rooms_needed_per_person": 3, "stay_share_per_person": 5600.0, "food_and_fun_per_person": 4400.0, "total_per_person": 1...
    [LC ReAct round 4] compute_trip_cost({'daily_spend_per_person': 1300, 'nights': 4, 'people': 6, 'room_price_per_night': 2500, 'travel_cost_per_person': 9000}) → {"rooms_needed_per_person": 3, "stay_share_per_person": 5000.0, "food_and_fun_per_person": 5200.0, "total_per_person": 1...

A: **Cost comparison for 6 friends – 4‑night trip**

| Destination | Travel cost / person | Room price / night | Rooms needed (2 people/room) | Stay‑share / person | Food & fun ( daily spend × nights ) / person | **Total / person** |
|-------------|---------------------|--------------------|------------------------------|--------------------|--------------------------------------------|-------------------|
| **Coorg**   | ₹1,000              | ₹2,800             | 3 rooms (6 ÷ 2)              | ₹5,600             | ₹1,100 × 4 = ₹4,400                         | **₹11,000** |
| **Manali**  | ₹9,000              | ₹2,500             | 3 rooms (6 ÷ 2)              | ₹5,000             | ₹1,300 × 4 = ₹5,200                         | **₹19,200** |

### Which is cheaper?
- **Coorg** costs **₹8,200 less per person** than Manali (₹11,000 vs ₹19,200).  
- That’s a **≈ 43 %** saving per traveler.

### Why the difference?
1. **Travel** – Bus to Coorg is only ₹1,000 per person, while getting to Manali (flight + bus) is ₹9,000.
2. **Daily spend** – Coorg’s average daily spend (₹1,100) is lower than Manali’s (₹1,300).
3. **Accommodation** – Although Coorg’s cottage is a little pricier per night (₹2,800 vs ₹2,500), the stay‑share per person ends up only ₹600 higher, which is far outweighed by the travel‑cost gap.

### Bottom line
For a group of six friends staying four nights, **Coorg is the clear budget‑friendlier option**, costing roughly **₹11,000 per person** compared with **₹19,200 per person** for Manali. If cost is the primary factor, go with Coorg. If you’re willing to spend more for the mountain‑scenery and cooler climate of Himachal, Manali remains an attractive (but pricier) alternative.
   Tools used: ['fetch_place', 'fetch_place', 'compute_trip_cost', 'compute_trip_cost']
   ReAct iterations: 5
   Total latency: 4679 ms

Q: We are 4 friends going to Goa for 3 nights. How much will the stay cost each of us?
Langchain Wrapper SDK: provider=groq  model=openai/gpt-oss-120b
    [LC ReAct round 1] fetch_place({'place': 'Goa'}) → {"place_id": "GOA", "name": "Goa", "trip_type": "Beach", "state": "Goa", "best_months": "Nov\u2013Feb", "stay_name": "Se...

A: Here’s the breakdown for the accommodation only:

| Item | Details |
|------|---------|
| **Number of friends** | 4 |
| **Rooms needed** | 2 rooms (each room fits 2 people) |
| **Room price per night** | ₹ 3,000 |
| **Nights** | 3 |
| **Total accommodation cost** | 2 rooms × ₹ 3,000 × 3 nights = **₹ 18,000** |
| **Cost per person** | ₹ 18,000 ÷ 4 people = **₹ 4,500** |

So each of you will pay **₹ 4,500** for the stay in Goa. (Travel, food and other expenses would be extra.)
   Tools used: ['fetch_place']
   ReAct iterations: 2
   Total latency: 1974 ms

Q: Can 3 friends do Manali for 4 nights with ₹20,000 each? Show the total per person.
Langchain Wrapper SDK: provider=groq  model=openai/gpt-oss-120b
    [LC ReAct round 1] fetch_place({'place': 'Manali'}) → {"place_id": "MANALI", "name": "Manali", "trip_type": "Hills", "state": "Himachal Pradesh", "best_months": "Mar\u2013Jun...
    [LC ReAct round 2] compute_trip_cost({'budget_per_person': 20000, 'daily_spend_per_person': 1300, 'nights': 4, 'people': 3, 'room_price_per_night': 2500, 'travel_cost_per_person': 9000}) → {"rooms_needed_per_person": 2, "stay_share_per_person": 6666.67, "food_and_fun_per_person": 5200.0, "total_per_person": ...

A: **Trip Summary – Manali (4 nights, 3 friends)**  

| Item | Cost (₹) |
|------|----------|
| **Travel (flight + bus)** | 9,000 per person |
| **Accommodation** (2‑person rooms, ₹2,500 per night) | 6,666.67 per person* |
| **Food + Activities** (₹1,300 per day × 4 days) | 5,200 per person |
| **Total per person** | **20,866.67** |

With 3 people you need **2 rooms** (each room holds 2 guests).  
Room cost = 2 rooms × ₹2,500 × 4 nights = ₹20,000 → split among 3 friends = **₹6,666.67** each.

---

### Budget Check
- **Budget per person:** ₹20,000  
- **Total required per person:** ₹20,866.67  
- **Result:** **Over budget by ₹866.67** per friend.

---

## What can be tweaked?

| Option | How it helps | Approx. saving |
|--------|--------------|----------------|
| **Cheaper travel** (e.g., train + bus) | Reduce travel cost by ~₹2,000‑₹3,000 | ₹2,000‑₹3,000 |
| **Lower‑cost stay** (budget guesthouse @ ₹1,800/night) | Cut accommodation share | ₹1,600 |
| **Shorten stay** (3 nights) | Fewer nights for both stay & daily spend | ₹1,300‑₹2,600 |
| **Reduce daily spend** (₹1,000/day) | Trim food & fun budget | ₹1,200 |

Even a modest adjustment—like switching to a ₹1,800‑per‑night guesthouse—brings the per‑person total down to roughly **₹19,200**, comfortably under the ₹20,000 limit.

Let me know which option (or combination) you’d like to explore, and I can recalculate the exact figures!
   Tools used: ['fetch_place', 'compute_trip_cost']
   ReAct iterations: 3
   Total latency: 2440 ms

Q: Calculate the trip cost per person: travel ₹1,200, stay share ₹2,400, daily spend ₹900 for 2 nights.
Langchain Wrapper SDK: provider=groq  model=openai/gpt-oss-120b

A: **Trip cost per person**

| Item | Cost (₹) |
|------|----------|
| Travel | 1,200 |
| Stay (share) | 2,400 |
| Daily spend (₹ 900 × 2 days) | 1,800 |
| **Total per person** | **5,400** |

So each friend would need to budget **₹ 5,400** for the 2‑night trip.
   Tools used: []
   ReAct iterations: 1
   Total latency: 7075 ms

----------------------------------------------------------------------
  Same multi-round result as demo_react_loop_langchain, but the loop is
  reused from LangChainLLM — no manual bind_tools, no hand-rolled loop.
----------------------------------------------------------------------
"""
def demo_react_loop_langchain_v2() -> None:
    """Same as demo_react_loop_langchain, but the loop lives INSIDE LangChainLLM.

    demo_react_loop_langchain() hand-binds the model (lc._llm.bind_tools(...)) and
    drives react_loop_langchain() itself. v2 just constructs LangChainLLM(tools=TOOLS)
    and calls invoke_with_multiple_tools_in_agentic_react_loop() — binding + the
    multi-round loop are both handled by the class.
    """
    print("\n" + "=" * 70)
    print("  DEMO: ReAct loop via LangChainLLM.invoke_with_multiple_tools_in_agentic_react_loop")
    print("=" * 70)

    # lc = LangChainLLM(tools=TOOLS)           # constructor binds tools + builds the execute-map
    prompt_role = "a helpful trip cost planner for a group of friends"

    questions = [
        "Compare Coorg vs Manali for 6 friends, 4 nights. Which is cheaper per person?",
        "We are 4 friends going to Goa for 3 nights. How much will the stay cost each of us?",
        "Can 3 friends do Manali for 4 nights with ₹20,000 each? Show the total per person.",
        "Calculate the trip cost per person: travel ₹1,200, stay share ₹2,400, daily spend ₹900 for 2 nights.",
    ]

    for q in questions:
        print(f"\nQ: {q}")
        result = LangChainLLM(tools=TOOLS).invoke_with_multiple_tools_in_agentic_react_loop(
                                                                                                Prompt(role=prompt_role, user_query=q),
                                                                                                max_iterations=5,
                                                                                            )
        print(f"\nA: {result['text']}")
        print(f"   Tools used: {[tc['name'] for tc in result['tool_calls']]}")
        print(f"   ReAct iterations: {result['iterations']}")
        print(f"   Total latency: {result['latency_ms']:.0f} ms")


    print("\n" + "-" * 70)
    print("  Same multi-round result as demo_react_loop_langchain, but the loop is")
    print("  reused from LangChainLLM — no manual bind_tools, no hand-rolled loop.")
    print("-" * 70 + "\n")


# ===========================================================================
# Demo 5 — LangChain prompt template + chain (NO tool calling)
# ===========================================================================
#
# HOW THIS DIFFERS FROM DEMOS 2–4:
#   Demos 2–4 let the MODEL decide which tools to call. Here PYTHON does the
#   DB lookup and the arithmetic itself, then hands the finished numbers to
#   the model only to WRITE THE EXPLANATION. The model never calls a tool —
#   it just turns structured data into friendly prose. This is the safe way
#   to present already-computed numbers (no risk of the model re-doing math).
#
# WHAT A ChatPromptTemplate IS:
#   A reusable message template with {named} slots. You fill the slots with a
#   dict at .invoke() time, so one template serves any destination.
#
# THE PIPE (|) CHAIN:
#   prompt | llm | StrOutputParser()  builds a Runnable:
#     prompt          → fills the template from your dict
#     llm             → sends the filled messages to the model (BASE model,
#                       no tools bound — we don't want tool calls here)
#     StrOutputParser → extracts the plain string from the AIMessage
#   LangChainLLM.chain() already wires exactly this pipe for you.

def demo_prompt_template_chain_with_manual_tool_calling(place: str = "Goa", people: int = 5,
                               nights: int = 3, budget_per_person: float = 8000) -> None:
    """DB → tool (plain Python) → LangChain chain that explains the numbers."""
    from gen_ai_core import Prompt   # already importable

    print("\n" + "=" * 70)
    print("  DEMO: ChatPromptTemplate + chain (Python computes, model explains)")
    print("=" * 70)

    # --- Step 1: DB lookup (plain Python, no LLM) ---
    db_record = fetch_place_fast(place)
    if not db_record:
        print(f"Place {place!r} not found.")
        return

    # --- Step 2: exact arithmetic via the tool, called as a LangChain tool ---
    # compute_trip_cost is a @tool (StructuredTool) → NOT plain-callable.
    # Use .invoke({dict}); it validates args against the schema, then runs.
    tool_result = compute_trip_cost.invoke({
        "travel_cost_per_person": db_record["travel_cost_per_person"],
        "room_price_per_night":   db_record["room_price_per_night"],
        "daily_spend_per_person": db_record["daily_spend_per_person"],
        "people":                 people,
        "nights":                 nights,
        "budget_per_person":      budget_per_person,
    })
    print(f"\n[Tool] compute_trip_cost → {tool_result}")


    # Merge the DB record + the tool's numbers into one flat dict of template
    # variables. compute_trip_cost returns *_per_person keys, so map them to
    # the template's shorter slot names. Extra keys in the dict are ignored.
    trip_explain_data_variables = {
        **db_record,
        "people": people,
        "nights": nights,

        **tool_result,          # ← replaces all 4 explicit retrievals; extras are harmless

        # for manual retrieval, you could uncomment the lines below and access each key individually
        # "rooms_needed_per_person": tool_result["rooms_needed_per_person"],
        # "stay_share_per_person":   tool_result["stay_share_per_person"],
        # "food_and_fun_per_person": tool_result["food_and_fun_per_person"],
        # "total_per_person":         tool_result["total_per_person"],
    }

    # --- Step 3.a.1: the reusable template ({slots} filled at invoke time) ---
    # RCTFC system prompt — note the {total_per_person} slot survives into the string
    # Intended slots → single braces: {total_per_person} ✅
    # Literal braces (e.g. a JSON example in output_format="Return {\"ok\": true}") → must be doubled: {{"ok": true}}, or ChatPromptTemplate throws a KeyError / missing-variable error.
    trip_cost_breakdown_explainer_system_prompt = Prompt(
        role="a trip planner for a group of friends",
        task="Explain the cost breakdown below in simple words.",
        constraints=[
            "The numbers were calculated by a trusted tool — do NOT redo the math.",
            "End your reply with exactly: COST_PER_PERSON: {total_per_person}",
        ],
    ).get_base_system_prompt()

    trip_explain_sys_and_usr_prompt = ChatPromptTemplate.from_messages([
        ("system", trip_cost_breakdown_explainer_system_prompt),                 # ← reused RCTFC scaffold, with a live {slot}
        ("human",
        "Trip: {name} ({trip_type}), best months {best_months}\n"
        "Group: {people} friends, {nights} nights at {stay_name}\n"
        "Travel: {travel_mode}, ₹{travel_cost_per_person} per person\n\n"
        "Tool results:\n"
        "  Rooms needed     : {rooms_needed_per_person}\n"
        "  Stay share       : ₹{stay_share_per_person}\n"
        "  Food and fun     : ₹{food_and_fun_per_person}\n"
        "  Total per person : ₹{total_per_person}"),
    ])

    # --- Step 3.a.2: build the chain (prompt | base_llm | StrOutputParser) ---
    # NOTE: .chain() returns a LangChain pipe (RunnableSequence) → only .invoke() works, NOT .invoke_with_tools().
    # To call tools, skip .chain() and use lc.invoke_with_tools(prompt, variables) directly (see demo_prompt_template_chain_v2).
    answer = LangChainLLM().chain(trip_explain_sys_and_usr_prompt).invoke(trip_explain_data_variables)

    
    '''
    # --- Step 3.b ---
    answer = LangChainLLM().chain(ChatPromptTemplate.from_messages([
                ("system", Prompt(
                        role="a trip planner for a group of friends",
                        task="Explain the cost breakdown below in simple words.",
                        constraints=[
                            "The numbers were calculated by a trusted tool — do NOT redo the math.",
                            "End your reply with exactly: COST_PER_PERSON: {total_per_person}",
                        ],
                    ).get_base_system_prompt()
                ),                 # ← reused RCTFC scaffold, with a live {slot}
                ("human",
                "Trip: {name} ({trip_type}), best months {best_months}\n"
                "Group: {people} friends, {nights} nights at {stay_name}\n"
                "Travel: {travel_mode}, ₹{travel_cost_per_person} per person\n\n"
                "Tool results:\n"
                "  Rooms needed     : {rooms_needed_per_person}\n"
                "  Stay share       : ₹{stay_share_per_person}\n"
                "  Food and fun     : ₹{food_and_fun_per_person}\n"
                "  Total per person : ₹{total_per_person}"
                ),
            ])).invoke({
                **db_record,
                "people": people,
                "nights": nights,
                **tool_result,          # ← replaces all 4 explicit retrievals; extras are harmless
            })
    '''

    '''
    from langchain_groq import ChatGroq
    from langchain_core.output_parsers import StrOutputParser
    answer = (ChatPromptTemplate.from_messages([
                ("system", Prompt(
                        role="a trip planner for a group of friends",
                        task="Explain the cost breakdown below in simple words.",
                        constraints=[
                            "The numbers were calculated by a trusted tool — do NOT redo the math.",
                            "End your reply with exactly: COST_PER_PERSON: {total_per_person}",
                        ],
                    ).get_base_system_prompt()
                ),                 # ← reused RCTFC scaffold, with a live {slot}
                ("human",
                "Trip: {name} ({trip_type}), best months {best_months}\n"
                "Group: {people} friends, {nights} nights at {stay_name}\n"
                "Travel: {travel_mode}, ₹{travel_cost_per_person} per person\n\n"
                "Tool results:\n"
                "  Rooms needed     : {rooms_needed_per_person}\n"
                "  Stay share       : ₹{stay_share_per_person}\n"
                "  Food and fun     : ₹{food_and_fun_per_person}\n"
                "  Total per person : ₹{total_per_person}"
                ),
            ]) | ChatGroq(model="openai/gpt-oss-120b", temperature=0.0) 
               | StrOutputParser()).invoke({
                **db_record,
                "people": people,
                "nights": nights,
                **tool_result,          # ← replaces all 4 explicit retrievals; extras are harmless
            })
        
    '''

    print(f"\n[Chain] explanation:\n{answer}")
    print("\n" + "-" * 70)
    print("  No tool calling by Model here — Via manual tool calling, Python did the DB lookup + math")
    print("  the model only turned the finished numbers into a human-friendly explanation.")
    print("-" * 70 + "\n")


# ===========================================================================
# Demo 5b — Pre-resolve the fetch, bind ONLY compute_trip_cost, single-pass
# ===========================================================================
#
# THE CONCEPT (collapsing the dependency graph in CODE instead of with a loop):
#   demo_single_pass_limitation showed that a fetch→compute question needs TWO
#   tool rounds, which single-pass cannot give — so it crashes or returns empty
#   unless the model gets lucky and batches a GUESSED compute (see README §4-6).
#
#   v2's trick: do the fetch in PYTHON (resolving the upstream dependency), then
#   bind ONLY compute_trip_cost. Now the model's graph is a single LEAF tool with
#   no upstream tool dependency:
#
#       [Python fetch]  →  compute_trip_cost  →  answer      (one tool layer)
#
#   A single tool round is enough — and it is RELIABLE, not luck-based, because:
#     • Only ONE tool is bound → nothing to mis-batch or mis-order (README §6).
#     • The REAL DB prices sit in the prompt → the compute runs on grounded data,
#       not a guess (avoids the silent-wrongness trap of README §4).
#
#   Contrast with v1 (demo_prompt_template_chain): v1 computed the numbers in
#   Python and the model only wrote prose (ZERO tool calls). v2 hands the model
#   the raw prices and lets it CALL the tool itself — exactly ONE tool round.
#
# REUSE: LangChainLLM(tools=[...]) binds the tool in its constructor, and
#   invoke_with_tools() runs the single-pass execute→summarise internally —
#   so this demo does NO manual bind_tools and NO hand-rolled loop.
#   PROMPT MIX: invoke_with_tools() now accepts a ChatPromptTemplate (+ variables),
#   so system = Prompt (RCTFC scaffold) and human = ChatPromptTemplate slots.

def demo_prompt_template_chain_with_llm_implicit_tool_calling(place: str = "Goa", people: int = 5,
                                  nights: int = 3, budget_per_person: float = 8000) -> None:
    """Pre-resolve the DB fetch in Python, bind ONLY compute_trip_cost, let the
    model make ONE grounded tool call — single-pass, no ReAct loop needed."""

    from gen_ai_core import Prompt

    print("\n" + "=" * 70)
    print("  DEMO: pre-resolve fetch + bind only compute_trip_cost (single-pass)")
    print("=" * 70)

    # --- Step 1: DB lookup in Python — resolves the UPSTREAM dependency ---
    db_record = fetch_place_fast(place)
    if not db_record:
        print(f"Place {place!r} not found.")
        return

    # --- Step 2: system (RCTFC Prompt) + human (ChatPromptTemplate) ---
    # No tool-RESULT slots here (that was v1) — the model PRODUCES those by calling
    # the tool. We DO pass the raw DB prices as {slots} so the single compute call
    # is GROUNDED, not guessed.
    trip_planner_system_prompt = Prompt(
        role="a trip planner for a group of friends",
        task="Call the compute_trip_cost tool with the numbers below, then explain the result in simple words.",
        constraints=[
            "Use the compute_trip_cost tool for ALL arithmetic — do NOT do the math yourself.",
            "End your reply with a line: COST_PER_PERSON: <total per person from the tool>",
        ],
    ).get_base_system_prompt()

    trip_planner_prompt = ChatPromptTemplate.from_messages([
        ("system", trip_planner_system_prompt),                 # ← reused RCTFC scaffold
        ("human",
        "Trip: {name} ({trip_type}), best months {best_months}\n"
        "Group: {people} friends, {nights} nights at {stay_name}\n"
        "Prices from our database (pass these to compute_trip_cost):\n"
        "  Room per night         : ₹{room_price_per_night}\n"
        "  Travel per person      : ₹{travel_cost_per_person}\n"
        "  Daily spend per person : ₹{daily_spend_per_person}\n"
        "Budget per person        : ₹{budget_per_person}"),
    ])

    # --- Step 3: bind ONLY compute_trip_cost via the constructor, then let
    #            invoke_with_tools() format the template + do the single-pass
    #            execute/summarise. (Full reuse — no manual orchestration here.)
    # NOTE: we pass the BARE LangChain tool — no TOOLS/TOOLS_MAP dict wrapper
    #       needed. The StructuredTool carries its own .name + schema, and
    #       LangChainLLM builds its execute-map from that directly.
    result = LangChainLLM(tools=[compute_trip_cost]).invoke_with_tools(trip_planner_prompt, {
        **db_record,
        "people": people,
        "nights": nights,
        "budget_per_person": budget_per_person,
    })

    '''
    result = LangChainLLM(provider = "groq", model = "openai/gpt-oss-120b", tools=[compute_trip_cost]).invoke_with_tools(
                                                                        ChatPromptTemplate.from_messages([
                                                                            ("system", Prompt(
                                                                                                role="a trip planner for a group of friends",
                                                                                                task="Call the compute_trip_cost tool with the numbers below, then explain the result in simple words.",
                                                                                                constraints=[
                                                                                                    "Use the compute_trip_cost tool for ALL arithmetic — do NOT do the math yourself.",
                                                                                                    "End your reply with a line: COST_PER_PERSON: <total per person from the tool>",
                                                                                                ],
                                                                                            ).get_base_system_prompt()
                                                                            ),                 # ← reused RCTFC scaffold

                                                                            ("human",
                                                                                "Trip: {name} ({trip_type}), best months {best_months}\n"
                                                                                "Group: {people} friends, {nights} nights at {stay_name}\n"
                                                                                "Prices from our database (pass these to compute_trip_cost):\n"
                                                                                "  Room per night         : ₹{room_price_per_night}\n"
                                                                                "  Travel per person      : ₹{travel_cost_per_person}\n"
                                                                                "  Daily spend per person : ₹{daily_spend_per_person}\n"
                                                                                "Budget per person        : ₹{budget_per_person}"
                                                                            ),
                                                                        ]), 

                                                                        {
                                                                            **db_record,
                                                                            "people": people,
                                                                            "nights": nights,
                                                                            "budget_per_person": budget_per_person,
                                                                        }
                                                                    )
    '''

    # --- Step 4: report the single tool round + final answer ---
    for tc in result["tool_calls"]:
        print(f"    [single tool round] {tc['name']}({tc['args']}) → {tc['result'][:120]}...")
    print(f"\n[Answer]\n{result['text']}")
    print("\n" + "-" * 70)
    print("  ONE tool round sufficed — the fetch→compute dependency was resolved")
    print("  in Python, leaving a single leaf tool for the model. Grounded (real")
    print("  DB prices in the prompt), so no guess and no ReAct loop needed.")
    print("-" * 70 + "\n")

# Manual Multi-pipeline
def demo_prompt_template_chain_with_llm_implicit_tool_calling_and_with_manual_seq_pipeline_cascading(place: str = "Goa", people: int = 5, nights: int = 3, budget_per_person: float = 8000) -> None:
    
    # --- Step 1: DB lookup in Python — resolves the UPSTREAM dependency ---
    db_record = fetch_place_fast(place)
    if not db_record:
        print(f"Place {place!r} not found.")
        return
    
    # --- Step 2: call LLM with single tool ---
    from gen_ai_core import Prompt                                                                                                           
    user_trip_explain_result = LangChainLLM(
                                        # provider = "groq", model = "openai/gpt-oss-120b", 
                                        tools=[compute_trip_cost]).invoke_with_tools(
                                                                            ChatPromptTemplate.from_messages([
                                                                                ("system", Prompt(
                                                                                                    role="a trip planner for a group of friends",
                                                                                                    task="Call the compute_trip_cost tool with the numbers below, then explain the result in simple words.",
                                                                                                    constraints=[
                                                                                                        "Use the compute_trip_cost tool for ALL arithmetic — do NOT do the math yourself.",
                                                                                                        "End your reply with a line: COST_PER_PERSON: <total per person from the tool>",
                                                                                                    ],
                                                                                                ).get_base_system_prompt()
                                                                                ),                 # ← reused RCTFC scaffold
    
                                                                                ("human",
                                                                                    "Trip: {name} ({trip_type}), best months {best_months}\n"
                                                                                    "Group: {people} friends, {nights} nights at {stay_name}\n"
                                                                                    "Prices from our database (pass these to compute_trip_cost tool):\n"
                                                                                    "  Room per night           : ₹{room_price_per_night}\n"
                                                                                    "  Travel per person        : ₹{travel_cost_per_person}\n"
                                                                                    "  Daily spend per person   : ₹{daily_spend_per_person}\n"
                                                                                    "  Budget per person        : ₹{budget_per_person}"
                                                                                ),
                                                                            ]), 
    
                                                                            {
                                                                                **db_record,
                                                                                "people": people,
                                                                                "nights": nights,
                                                                                "budget_per_person": budget_per_person,
                                                                            }
                                                                        )

    budget_cost_breakdown = user_trip_explain_result['text']
    trip_decision_result = LangChainLLM(
                                        # provider = "groq", model = "openai/gpt-oss-120b", 
                                        # tools=[compute_trip_cost]
                                        ).invoke_with_tools(
                                                                ChatPromptTemplate.from_messages([
                                                                    ("system", Prompt(
                                                                                        role="the group's money-minded friend.",
                                                                                        context="Money left per person = budget - total cost per person.",
                                                                                        task="Check if within budget. If over budget, suggest one simple change (fewer nights, cheaper place, more friends).",
                                                                                        output_format="Say clearly: GO (within budget) or NOT YET (over budget).",
                                                                                    ).get_base_system_prompt()
                                                                    ),                 # ← reused RCTFC scaffold

                                                                    ("human",
                                                                        "Trip: {name} | Budget per person: ₹{budget_per_person}\n\n"
                                                                        "Cost breakdown:\n{budget_cost_breakdown}"
                                                                    ),
                                                                ]), 

                                                                {
                                                                    "name":                         db_record["name"],
                                                                    "budget_per_person":            budget_per_person,
                                                                    "budget_cost_breakdown":        budget_cost_breakdown,      # ← llm-1's output is feedback cascaded to llm-2's input
                                                                }
                                        )
    print(f"\n--- Go or Not Yet ---\n{trip_decision_result['text']}")


# ===========================================================================
# Demo: same sys prompt + RAG context + user query as demo_run_agent,
#       but driven by LangChainLLM.invoke_with_tools (single-pass, no loop)
# ===========================================================================

def demo_run_agent():
    from demo_driver.demo_rag_concepts.demo_rag import index_sample_trip_knowledge_base_src_doc_into_vector_db, top_k_retrieve_trip_chunk_from_vector_db
    index_sample_trip_knowledge_base_src_doc_into_vector_db()

    queries = [
        "Where should I go to see the sea in winter?",
        "Is it safe to go to the mountains in the rainy season?",
        "How do we split hotel rooms between friends?",
        "how do we split the cost?",

        "We are 4 friends with ₹12,000 each. Can we do Goa for 3 nights?",
        "Is Manali a good idea in July?",
        "How much is Hampi for 5 friends, 2 nights?",
        "Which trips fit ₹8,000 each for 3 friends, 2 nights?"
    ]

    user_question_query = (
                            # "Place: {place} ({trip_type}) | Month: {month}\n"
                            # "Friends: {people} | Nights: {nights} | Budget per person: ₹{budget_per_person}\n"
                            f"{queries[4]}"
                            )

    # Retrieve RAG context FIRST so it can be embedded directly into the prompt string.
    # (rag_context uses an f-string, so retrieved_context must exist before Prompt() is called)
    retrieved_context = "\n\n".join(
        f"[S{r}] {chunk}"
        for r, chunk in enumerate(
            top_k_retrieve_trip_chunk_from_vector_db(user_question_query, where={"topic": "money"}),
            start=1,
        )
    )

    sys_prompt = Prompt(
                            role = "You are Trip Buddy, a cheerful trip planner for groups of friends travelling from Bengaluru.",
                            task = (
                                "When the user asks about a trip:\n"
                                "1. Use fetch_destinations to fetch the place's prices.\n"
                                "2. Use compute_trip_cost for exact arithmetic (never do the maths yourself)\n"
                                "3. Give a clear answer: can they afford it, cost per person, and 1-2 useful tips\n"

                                # "Answer the question using ONLY the sources below.\n"
                                # "Cite sources like [S1].\n"
                                # "If the answer is not in the sources, say you don't know.\n"

                                "If the number of friends or nights is missing, ask for it before calculating.\n"
                                "When the user asks to list places, call list_destinations."
                            ),
                            rag_context=f"If the answer is not in the given context, say you don't know.\n Travel notebook (use this for tips and warnings):\n{retrieved_context}",
                        ).get_base_system_prompt()

    from gen_ai_core.agents.simple_react_agent import ReActAgent
    # run_agent(user_question, system_prompt) — note argument order: user question first, system prompt second
    # final_answer = ReActAgent(tools = TOOLS_ANNOTATED).run_agent(user_question_query, sys_prompt) # uses default LC
    final_answer = ReActAgent().run_agent(user_question_query, sys_prompt) # uses default LC
    # final_answer = ReActAgent(LangChainLLM(tools=TOOLS_ANNOTATED)).run_agent_2(user_question_query, sys_prompt)
    # final_answer = ReActAgent(RawLLM(tools=TOOLS)).run_agent_2(user_question_query, sys_prompt)
    print(f"\n[Agent] Trip Buddy answered:\n{final_answer}")

#
# WHAT CHANGES vs demo_run_agent:
#   demo_run_agent  → ReActAgent (multi-round loop via LangChainLLM.invoke_raw)
#   this demo       → LangChainLLM.invoke_with_tools (single-pass, one tool round)
#
# EXPECTATION:
#   Q4 ("4 friends, ₹12k, Goa 3 nights") needs fetch_place THEN compute_trip_cost.
#   If the model batches them (guessing prices) the answer may look correct —
#   but it is luck-based, not grounded (see LEARNER-NOTES §4).
#   If the model sequences them (fetch first, then compute), the second tool call
#   is silently dropped and the answer comes back incomplete.
#   Compare the output with demo_run_agent to see the difference.

def demo_run_agent_via_langchain_single_pass() -> None:
    """Same sys prompt + RAG context + user query as demo_run_agent,
    but via LangChainLLM.invoke_with_tools — single-pass (one tool round)."""
    from demo_driver.demo_rag_concepts.demo_rag import (
        index_sample_trip_knowledge_base_src_doc_into_vector_db,
        top_k_retrieve_trip_chunk_from_vector_db,
    )
    index_sample_trip_knowledge_base_src_doc_into_vector_db()

    queries = [
        "Where should I go to see the sea in winter?",
        "Is it safe to go to the mountains in the rainy season?",
        "How do we split hotel rooms between friends?",
        "how do we split the cost?",

        "We are 4 friends with ₹12,000 each. Can we do Goa for 3 nights?",
        "Is Manali a good idea in July?",
        "How much is Hampi for 5 friends, 2 nights?",
        "Which trips fit ₹8,000 each for 3 friends, 2 nights?"
    ]

    user_question_query = f"{queries[4]}"  # same query as demo_run_agent

    # Retrieve RAG context FIRST (same as demo_run_agent — rag_context is an f-string)
    retrieved_context = "\n\n".join(
        f"[S{r}] {chunk}"
        for r, chunk in enumerate(
            top_k_retrieve_trip_chunk_from_vector_db(user_question_query, where={"topic": "money"}),
            start=1,
        )
    )

    # LangChainLLM.invoke_with_tools — single-pass, one tool round
    # Uses TOOLS_ANNOTATED (same tool set as demo_run_agent's ReActAgent)
    # Prompt fields are identical to demo_run_agent's sys_prompt — invoke_with_tools
    # calls get_base_system_prompt() internally via _coerce_to_lc_messages → to_lc_messages
    result = LangChainLLM(tools=TOOLS_ANNOTATED).invoke_with_tools(
                                                                        Prompt(
                                                                            role="You are Trip Buddy, a cheerful trip planner for groups of friends travelling from Bengaluru.",
                                                                            task=(
                                                                                "When the user asks about a trip:\n"
                                                                                "1. Use fetch_destinations to fetch the place's prices.\n"
                                                                                "2. Use compute_trip_cost for exact arithmetic (never do the maths yourself)\n"
                                                                                "3. Give a clear answer: can they afford it, cost per person, and 1-2 useful tips\n"
                                                                                "If the number of friends or nights is missing, ask for it before calculating.\n"
                                                                                "When the user asks to list places, call list_destinations."
                                                                            ),
                                                                            rag_context=f"If the answer is not in the given context, say you don't know.\n Travel notebook (use this for tips and warnings):\n{retrieved_context}",
                                                                            user_query=user_question_query,
                                                                        )
                                                                    )

    print(f"\n[LangChain single-pass] Trip Buddy answered:\n{result['text']}")
    if result["tool_calls"]:
        print(f"   Tools used: {[tc['name'] for tc in result['tool_calls']]}")
    else:
        print("   No tool calls made (model answered from context / training knowledge)")
    print("\n\n")


# ===========================================================================
# Demo: same sys prompt + RAG context + user query as demo_run_agent,
#       but driven by RawLLM.generate_response_content (single-pass, no loop)
# ===========================================================================
#
# WHAT CHANGES vs demo_run_agent:
#   demo_run_agent  → ReActAgent (multi-round loop via LangChainLLM.invoke_raw)
#   this demo       → RawLLM.generate_response_content (single-pass)
#
# EXPECTATION:
#   Same single-pass limitation as demo_run_agent_via_langchain_single_pass,
#   but with the LOUD failure mode: if the model sequences its tool calls
#   (fetch first, then compute), the second call is rejected with a 400 crash
#   because RawLLM pops tools before the second API call (see LEARNER-NOTES §5).
#   If it batches (guesses prices), it may appear to succeed silently — same
#   silent-wrongness risk as LangChain single-pass (see LEARNER-NOTES §4).

def demo_run_agent_via_raw_llm_single_pass() -> None:
    """Same sys prompt + RAG context + user query as demo_run_agent,
    but via RawLLM.generate_response_content — single-pass (one tool round).
    May crash with 400 if the model sequences its tool calls."""
    from demo_driver.demo_rag_concepts.demo_rag import (
        index_sample_trip_knowledge_base_src_doc_into_vector_db,
        top_k_retrieve_trip_chunk_from_vector_db,
    )
    index_sample_trip_knowledge_base_src_doc_into_vector_db()

    queries = [
        "Where should I go to see the sea in winter?",
        "Is it safe to go to the mountains in the rainy season?",
        "How do we split hotel rooms between friends?",
        "how do we split the cost?",

        "We are 4 friends with ₹12,000 each. Can we do Goa for 3 nights?",
        "Is Manali a good idea in July?",
        "How much is Hampi for 5 friends, 2 nights?",
        "Which trips fit ₹8,000 each for 3 friends, 2 nights?"
    ]

    user_question_query = f"{queries[4]}"  # same query as demo_run_agent

    # Retrieve RAG context FIRST (same as demo_run_agent — rag_context is an f-string)
    retrieved_context = "\n\n".join(
        f"[S{r}] {chunk}"
        for r, chunk in enumerate(
            top_k_retrieve_trip_chunk_from_vector_db(user_question_query, where={"topic": "money"}),
            start=1,
        )
    )

    # RawLLM.generate_response_content — single-pass, pops tools before 2nd call
    # Uses TOOLS (plain JSON schema dicts with "name"/"description"/"parameters"/"function")
    # NOT TOOLS_ANNOTATED — RawLLM reads t["name"] / t["function"] directly and cannot
    # accept LangChain @tool objects.  TOOLS_ANNOTATED is for LangChainLLM / ReActAgent.
    # Same underlying functions (fetch_place_fast, compute_trip_cost) — only the wrapper format differs.
    try:
        result = RawLLM(tools=TOOLS).generate_response_content(
                                                                    Prompt(
                                                                        role="You are Trip Buddy, a cheerful trip planner for groups of friends travelling from Bengaluru.",
                                                                        task=(
                                                                            "When the user asks about a trip:\n"
                                                                            "1. Use fetch_destinations to fetch the place's prices.\n"
                                                                            "2. Use compute_trip_cost for exact arithmetic (never do the maths yourself)\n"
                                                                            "3. Give a clear answer: can they afford it, cost per person, and 1-2 useful tips\n"
                                                                            "If the number of friends or nights is missing, ask for it before calculating.\n"
                                                                            "When the user asks to list places, call list_destinations."
                                                                        ),
                                                                        rag_context=f"If the answer is not in the given context, say you don't know.\n Travel notebook (use this for tips and warnings):\n{retrieved_context}",
                                                                        user_query=user_question_query,
                                                                    )
                                                                )
        print(f"\n[RawLLM single-pass] Trip Buddy answered:\n{result.text}")
        if result.tool_calls:
            print(f"   Tools used: {[tc['name'] for tc in result.tool_calls]}")
        else:
            print("   No tool calls made (model answered from context / training knowledge)")
        print(f"   ({result.latency_ms:.0f} ms, {result.input_tokens} in / {result.output_tokens} out)")
    except Exception as e:
        # Expected if model sequences calls: 400 "Tool choice is none, but model called a tool"
        print(f"\n[RawLLM single-pass] CRASHED (expected for multi-step questions): {type(e).__name__}: {e}")
        print("   → The model tried to call a tool on round 2, but RawLLM had already removed them.")
        print("   → Use demo_run_agent (ReActAgent) or demo_react_loop for multi-step questions.")
    print("\n\n")


# ===========================================================================
# Demo: Stateless vs Stateful conversation using run_trip_buddy_agent_2
# ===========================================================================
#
# STATELESS (demo_stateless_conversation):
#   Each call to run_trip_buddy_agent_2 passes an empty session_mem=[].
#   The agent has no memory of prior turns within the session.
#   Follow-up questions like "make it 5 friends instead" fail because
#   there is no prior context — the agent treats every question as brand new.
#
# STATEFUL (demo_stateful_conversation):
#   session_mem is owned by the caller and fed back each turn via
#   run_trip_buddy_agent_2_with_session_mem. The returned updated list
#   becomes the input to the next call — a stateful feedback loop.
#   Follow-up questions resolve correctly because the model receives
#   the full prior conversation as context.
#   At the end, save_session flushes short-term → long-term memory.
#
# SAME question sequence in both — the contrast in answers shows why
# session memory matters for multi-turn conversations.

def demo_stateless_conversation() -> None:
    """Each question is independent — no session history carried forward.

    Demonstrates the stateless pattern: run_trip_buddy_agent_2 is called
    with [] every time, so the agent never sees prior turns. Follow-up
    questions that refer to earlier context ("make it 5 friends instead")
    get incomplete or confused answers because there is no shared state.
    """
    from gen_ai_core.agents.simple_react_agent import ReActAgent
    print("\n" + "=" * 70)
    print("  DEMO: Stateless conversation (no session memory)")
    print("=" * 70)

    agent = ReActAgent(llm=LangChainLLM(tools=TOOLS_ANNOTATED), max_steps=20)

    questions = [
        "We are 4 friends with ₹12,000 each. Can we do Goa for 3 nights?",
        "What if we make it 5 friends instead?",  # ← breaks: agent has no memory of "4 friends / Goa"
        "How about Manali for the same group?",   # ← breaks: "same group" refers to nothing
    ]

    for q in questions:
        print(f"\nYou: {q}")
        # passing [] every time — no history carried forward, each call is fully independent
        reply = agent.run_trip_buddy_agent_2(q, [])
        print(f"Trip Buddy: {reply[:300]}...")

    print("\n" + "-" * 70)
    print("  Notice: Q2 and Q3 gave incomplete/confused answers because the agent")
    print("  had no memory of Q1. Each call started fresh with an empty context.")
    print("-" * 70 + "\n")


def demo_stateful_conversation() -> None:
    """Session history is carried forward — each turn sees all prior context.

    Demonstrates the stateful pattern: run_trip_buddy_agent_2_with_session_mem
    returns the updated session_mem list, which the caller passes back on the
    next turn. The agent receives the full conversation history each time, so
    follow-up questions ("make it 5 friends instead") resolve correctly.

    At the end, save_session flushes short-term → long-term memory so the
    group's preferences are remembered across future sessions.
    """
    from gen_ai_core.agents.simple_react_agent import ReActAgent, ltm
    from gen_ai_core.agents.memory.agent_memory import save_session
    print("\n" + "=" * 70)
    print("  DEMO: Stateful conversation (session memory carried forward)")
    print("=" * 70)

    agent = ReActAgent(llm=LangChainLLM(tools=TOOLS_ANNOTATED), max_steps=20)
    session_mem = []  # ← caller owns the state; starts empty each session

    questions = [
        "We are 4 friends with ₹12,000 each. Can we do Goa for 3 nights?",
        "What if we make it 5 friends instead?",  # ← works: agent sees Q1 in session_mem
        "How about Manali for the same group?",   # ← works: agent knows group size from history
    ]

    for q in questions:
        print(f"\nYou: {q}")
        # pass session_mem in → get updated session_mem back → feed to next turn
        session_mem = agent.run_trip_buddy_agent_2_with_session_mem(q, session_mem)
        # last two items are always the user turn and the assistant reply just added
        print(f"Trip Buddy: {session_mem[-1]['content'][:300]}...")

    # end of session: flush short-term → long-term memory so group preferences persist
    # LangChainLLM()._llm_base is the plain model without tools — extraction needs no tools
    items, report =  agent.save_session_to_ltm([{"role": m["role"], "content": text_of(m["content"])} for m in (session_mem or [])])
    print(f"\n[Memory pipeline: {len(items)} item(s) extracted from {len(session_mem)} messages]")
    for r in report:
        old = f" (was: {r['old']})" if r.get("old") else ""
        print(f"  {r['action']} {r['type']}: {r['text']}{old}")

    print("\n" + "-" * 70)
    print("  Notice: Q2 and Q3 resolved correctly because session_mem carried")
    print("  the full prior context. Long-term memory was saved at the end.")
    print("-" * 70 + "\n")

def demo_stateless_interactive_chat() -> None:
    from gen_ai_core.agents.simple_react_agent import ReActAgent
    print("\n" + "=" * 70)
    print("  DEMO: Stateless conversation (no session memory — each turn is independent)")
    print("=" * 70)

    agent = ReActAgent(llm=LangChainLLM(tools=TOOLS_ANNOTATED), max_steps=20)
    while True:
        user_input = input("You: ").strip()
        # pass current session_mem in, get updated session_mem back
        reply = agent.run_trip_buddy_agent_2(user_input)
        # last item is always the assistant reply
        print(f"Trip Buddy: {reply[:1000]}")

        if user_input.lower() in ("quit", "exit"):
            break

def text_of(content) -> str:
    """Chat UIs sometimes store a message as plain text, sometimes as a list of parts. Get the text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)

def demo_stateful_interactive_chat() -> None:
    from gen_ai_core.agents.simple_react_agent import ReActAgent
    print("\n" + "=" * 70)
    print("  DEMO: Stateful conversation (session memory carried forward)")
    print("=" * 70)

    agent = ReActAgent(llm=LangChainLLM(tools=TOOLS_ANNOTATED), max_steps=20)
    session_mem = []  # ← caller owns the state; starts empty each session
    while True:
        user_input = input("You: ").strip()
        # pass current session_mem in, get updated session_mem back
        session_mem = agent.run_trip_buddy_agent_2_with_session_mem(user_input, session_mem)
        # last item is always the assistant reply
        print(f"Trip Buddy: {session_mem[-1]['content']}")

        if user_input.lower() in ("quit", "exit"):
            options = input("Would you like to save the session [y/N]: ").strip()
            if options.lower in ("y", "yes", "yeah"):
                chat = [{"role": m["role"], "content": text_of(m["content"])} for m in (session_mem or [])]
                if not chat:
                    print("Nothing to save: the session chat is empty.")
                    break
                _, report = agent.save_session_to_ltm(chat)
                saved_lines = [f"**Saved from {len(chat)} chat messages:**"]
                saved_lines += [f"- `{r['action']}` {r['type']}: {r['text']}" + (f" (was: {r['old']})" if r.get("old") else "")
                          for r in report] or ["- nothing worth remembering"]
                print("[memory] pipeline:", [(r["action"], r["type"]) for r in report])
                print("\n".join(saved_lines))
            break


# uv run --active python demo_driver/my_trip_planner_demo/my_trip_planner.py
def main() -> None:
    banner("LLM with No In-Built Tool Calling Capability")
    # demo_my_trip_cost_breakdown_using_lc_llm_with_no_tools_call_but_passing_tool_results_manually()
    # demo_my_trip_cost_breakdown_using_lc_llm_with_no_tools_call_but_using_own_decision_intelligence()
    # demo_my_trip_budget_decision_analysis_using_lc_llm_with_no_tools_call_but_passing_tool_results_manually_plus_own_intelligence_calculation()
    # demo_my_trip_advising_based_on_grounded_external_knowledge_base_instead_of_own_knowledge()

    # demo_prompt_template_chain_with_llm_implicit_tool_calling_and_with_manual_seq_pipeline_cascading()

    # demo_single_pass_limitation_using_langchain_llm()             # single-pass (LangChain for Q1): Q1/Q2 work, Q3 crashes
    # demo_single_pass_limitation_using_raw_llm()                   # single-pass (RawLLM throughout): Q1/Q2 work, Q3 crashes
    #
    # demo_prompt_template_chain_with_manual_tool_calling()         # ChatPromptTemplate + chain — model explains, Python computes
    # demo_prompt_template_chain_with_llm_implicit_tool_calling()   # pre-resolve fetch + bind only compute_trip_cost (single-pass tool call)
    #
    # demo_react_loop()                                             # ReAct loop (raw SDK) solves Q3
    # demo_react_loop_v2()                                          # ReAct loop via RawLLM.invoke_with_multiple_tools_in_agentic_react_loop
    # demo_react_loop_langchain()                                   # ReAct loop (LangChain) — same tools, same result
    # demo_react_loop_langchain_v2()                                # ReAct loop via LangChainLLM.invoke_with_multiple_tools_in_agentic_react_loop
    # demo_run_agent()
    # demo_run_agent_via_langchain_single_pass()                    # same agent query, single-pass via LangChainLLM.invoke_with_tools (quiet failure)
    # demo_run_agent_via_raw_llm_single_pass()                      # same agent query, single-pass via RawLLM.generate_response_content (loud crash)
    #
    # demo_stateless_conversation()                                 # same 3 questions, no session memory — Q2/Q3 fail (no prior context)
    # demo_stateful_conversation()                                  # same 3 questions, session memory fed back — Q2/Q3 resolve correctly + LTM saved
    # demo_stateless_interactive_chat()
    demo_stateful_interactive_chat()

if __name__ == "__main__":
    main()

