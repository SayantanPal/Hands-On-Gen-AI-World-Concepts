from __future__ import annotations

import json
from typing import Any

from config.settings import Settings, get_settings
from gen_ai_core.llm.langchain_llm import LangChainLLM
from gen_ai_core.llm.raw_llm import RawLLM
from capability.demo_tools import TOOLS_ANNOTATED, TOOLS
from rag.rag_core import embedder
from gen_ai_core.agents.memory.agent_memory import LongTermMemory

SHORT_TERM_LIMIT = 10                    # how many recent chat messages we send with each question
def trim(messages: list[dict], keep_last: int = 10) -> list[dict]:
    """Short-term memory has a size limit (the context window). Keep only the last few messages."""
    return messages[-keep_last:]

def text_of(content) -> str:
    """Chat UIs sometimes store a message as plain text, sometimes as a list of parts. Get the text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)

class ReActAgent:
    def __init__(self,
                 llm: LangChainLLM | RawLLM | None = None,
                 tools: list[Any] | None = None,
                 settings: Settings | None = None,
                 max_steps: int = 8):
        self.max_steps = max_steps
        self.ltm = LongTermMemory(embed=embedder.get_embedder_model(kind="huggingface"))

        # Derive the right tools format from the LLM type:
        #   RawLLM       → needs plain-dict TOOLS       (t["name"] / t["function"])
        #   LangChainLLM → needs StructuredTool TOOLS_ANNOTATED (t.name / t.invoke())
        # If NO llm is passed, DEFAULT to LangChainLLM + TOOLS_ANNOTATED.
        # If tools is already passed to LLM then tools passed to LLM constructor gets priority over Agent class constructor wrapper
        if isinstance(llm, RawLLM):
            self.llm = llm
            # get_tools() is the public accessor — avoids coupling to the private _tools attribute.
            # Falls back to the constructor's tools arg, then module-level TOOLS.
            self.raw_tools = llm.get_tools() or tools or TOOLS
            self.tool_map = {}                        # unused on RawLLM path; run_agent/run_agent_2 need LangChainLLM
        else: # fallback to langchain
            # Derive lc_tools first — self.llm construction depends on it.
            # Priority: tools already bound on the passed-in LLM → constructor tools arg → module default.
            # get_tools() returns [] (falsy) when LangChainLLM was constructed without tools,
            # so the fallback chain correctly reaches TOOLS_ANNOTATED in that case.
            self.lc_tools = (llm.get_tools() if isinstance(llm, LangChainLLM) else None) or tools or TOOLS_ANNOTATED
            self.tool_map = {t.name: t for t in self.lc_tools}
            # Use the passed-in LLM if it already has tools bound; otherwise construct a fresh one.
            # When llm=None (default path), always construct fresh with self.lc_tools.
            # When a LangChainLLM with no tools is passed, construct fresh so self.llm and
            # self.lc_tools stay in sync — a toolless LangChainLLM would never emit tool_calls.
            if isinstance(llm, LangChainLLM) and llm.get_tools():
                self.llm = llm                                                           # reuse — tools already bound
            else:
                self.llm = LangChainLLM(settings or get_settings(), tools=self.lc_tools) # construct fresh


    # ── Encapsulated multi-round loop — counterpart to run_agent ──────────────────────────
    # run_agent   → manually drives the ReAct loop ONLY using LangChainLLM: invoke_raw → inspect tool_calls → loop
    # run_agent_2 → delegates the loop to LangChainLLM/RawLLM .invoke_with_multiple_tools_in_agentic_react_loop
    #               Same multi-round capability, the loop logic lives inside LangChainLLM.
    #

    # ── Simple agent ReAct loop using LangChainLLM ─────────────────────────────────────────────────────────
    # run_agent calls self.llm.invoke_raw(messages) — this is still a LangChainLLM-only method
    def run_agent(self, user_question: str, system_prompt: str) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
        messages: list[Any] = [SystemMessage(content=system_prompt),
                               HumanMessage(content=user_question)]

        for iteration in range(1, self.max_steps + 1):  # 1-based so the log reads "round 1", "round 2", ...
            response = LangChainLLM(tools=TOOLS_ANNOTATED).invoke_raw(messages)
            # response = self.llm.invoke_raw(messages) # invoke_raw returns the raw AIMessage — tool_calls intact — so the loop can inspect and continue
            messages.append(response)

            # No tool calls requested → the model is done, this is the final answer
            if not getattr(response, "tool_calls", None):
                return getattr(response, "text", None) or response.content

            for tc in response.tool_calls: # Act: run each requested tool
                result = self.tool_map[tc["name"]].invoke(tc["args"])
                result_str = json.dumps(result) if not isinstance(result, str) else result
                print(f"    [LC ReAct round {iteration}] {tc['name']}({tc['args']}) → {result_str[:120]}...") # print(f"  [tool] {tc['name']}({tc['args']}) → {result}")
                messages.append(ToolMessage(content=json.dumps(result), tool_call_id=tc["id"])) # Observe: hand the result back to agent

        return "Stopped: too many tool calls without a final answer. I had to stop after too many steps. Try asking about one place at a time."

    # ── RawLLM encapsulated loop — raw-SDK counterpart to run_agent_2 ─────────────────────
    # run_agent_2  → LangChainLLM + TOOLS_ANNOTATED + list[BaseMessage]
    # run_agent_2  → RawLLM       + TOOLS           + list[role dicts]
    #
    # Same signature (user_question, system_prompt) and same multi-round capability.

    def run_agent_2(self, user_question: str, system_prompt: str, session_mem: list | None) -> str:
        """Multi-round ReAct loop — delegates to LangChainLLM.invoke_with_multiple_tools_in_agentic_react_loop.

        Functionally equivalent to run_agent (both are multi-round), but the loop
        is encapsulated inside LangChainLLM rather than hand-driven here.
        invoke_with_multiple_tools_in_agentic_react_loop accepts list[BaseMessage]
        directly, so the message structure is identical to run_agent.
        Inject session history between system and current user turn
        """
        if isinstance(self.llm, RawLLM):
            # RawLLM expects role dicts — pass the already-rendered system_prompt directly.
            # _coerce_to_role_dicts branch 2 accepts list[dict] and passes it through as-is.
            messages = [{"role": "system", "content": system_prompt}]
            if session_mem: # short-term session memory
                for m in trim(session_mem, SHORT_TERM_LIMIT):
                    # m["role"] is already "user" or "assistant" in the session dict format — those are valid OpenAI role strings
                    # here it does not require explicit message object based on role check
                    messages.append({"role": m["role"], "content": text_of(m["content"])})
            messages.append({"role": "user", "content": user_question})
        else:
            from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
            # Same message list as run_agent — the loop method accepts list[BaseMessage]
            # via _coerce_to_lc_messages branch 2 (isinstance(prompt, list)).
            messages: list[Any] = [SystemMessage(content=system_prompt)]
            if session_mem: # short-term session memory
                for m in trim(session_mem, SHORT_TERM_LIMIT):
                    text = text_of(m["content"])
                    messages.append(HumanMessage(content=text) if m["role"] == "user" else AIMessage(content=text))
            messages.append(HumanMessage(content=user_question))
        result = self.llm.invoke_with_multiple_tools_in_agentic_react_loop(messages, max_iterations=self.max_steps)
        return result["text"]


    # A. run_trip_buddy_agent   → always RawLLM   + TOOLS            + Prompt passed to invoke_with_multiple_tools_in_agentic_react_loop
    # B. run_trip_buddy_agent_2 → RawLLM/LangChainLLM + TOOLS_ANNOTATED + same Prompt, rendered to system_prompt string, delegates to run_agent_2
    #
    # Same role/task/RAG context — different engine. run_agent_2 accepts (user_question, system_prompt)
    # so Prompt.get_base_system_prompt() renders role+task+rag_context into the system string,
    # and user_question_query is passed as the user turn.



    # A. ── RawLLM demo multi-round ReAct loop — raw SDK counterpart to run_agent USING RCTFC SYS PROMPT + DB TOOLS + CALC. TOOLS + BASIC RAG ──────────────────
    # run_agent          → LangChainLLM + TOOLS_ANNOTATED        (LangChain ReAct loop via invoke_raw)
    # run_trip_buddy_agent → RawLLM + TOOLS (not ANNOTATED one)  (raw SDK ReAct loop via invoke_with_multiple_tools_in_agentic_react_loop)
    #
    # Same multi-round capability, different engine.
    # RAG context is retrieved internally so the caller only passes the user question.
    # Compare output with run_agent to see that both engines produce the same result — only the plumbing differs.
    def run_trip_buddy_agent(self, user_question_query: str) -> str:
        """Multi-round ReAct loop using RawLLM + TOOLS (plain dicts).

        RAG context is retrieved internally (same index + top_k calls as
        demo_run_agent_via_raw_llm_single_pass). Tools stay bound on every
        round so sequential calls (fetch_place → compute_trip_cost) work.

        Raw SDK counterpart to run_agent — same result, different engine.
        """
        from gen_ai_core.prompts.prompt import Prompt
        from demo_driver.demo_rag_concepts.demo_rag import (
            index_sample_trip_knowledge_base_src_doc_into_vector_db,
            top_k_retrieve_trip_chunk_from_vector_db,
        )
        # RAG retrieval — same pattern as demo_run_agent_via_raw_llm_single_pass
        index_sample_trip_knowledge_base_src_doc_into_vector_db()
        retrieved_context = "\n\n".join(
            f"[S{r}] {chunk}"
            for r, chunk in enumerate(
                top_k_retrieve_trip_chunk_from_vector_db(user_question_query, where={"topic": "money"}),
                start=1,
            )
        )

        # Use self.raw_tools if a RawLLM was passed to __init__ (plain dicts already set).
        # Otherwise fall back to the module-level TOOLS — RawLLM always needs plain dicts,
        # never TOOLS_ANNOTATED (StructuredTool objects have no ["name"] key → KeyError).
        raw_tools = getattr(self, "raw_tools", TOOLS)

        # invoke_with_multiple_tools_in_agentic_react_loop keeps tools bound every round —
        # no single-pass limitation. The model can call fetch_place then compute_trip_cost
        # in separate rounds, same as run_agent does via LangChainLLM.invoke_raw.

        # It always uses RawLLM, regardless of what you passed to __init__. It constructs a brand-new RawLLM instance every call. The self.llm you injected (whether RawLLM or LangChainLLM) is completely ignored.
        # The only thing it picks up from self is self.raw_tools (the tool list), not the LLM itself.
        result = RawLLM(tools=raw_tools).invoke_with_multiple_tools_in_agentic_react_loop(
                                                                                            Prompt(
                                                                                                role="You are Trip Buddy, a cheerful trip planner for groups of friends travelling from Bengaluru.",
                                                                                                task=(
                                                                                                    "When the user asks about a trip:\n"
                                                                                                    "1. Use fetch_place to fetch the place's prices.\n"
                                                                                                    "2. Use compute_trip_cost for exact arithmetic (never do the maths yourself)\n"
                                                                                                    "3. Give a clear answer: can they afford it, cost per person, and 1-2 useful tips\n"
                                                                                                    "If the number of friends or nights is missing, ask for it before calculating.\n"
                                                                                                    "When the user asks to list places, call list_destinations."
                                                                                                ),
                                                                                                rag_context=f"If the answer is not in the given context, say you don't know.\n Travel notebook (use this for tips and warnings):\n{retrieved_context}",
                                                                                                user_query=user_question_query,
                                                                                            ),
                                                                                            max_iterations=self.max_steps,  # honours the constructor's max_steps cap
                                                                                        )
        return result["text"]

    # B.
    def run_trip_buddy_agent_2(self, user_question_query: str, session_mem: list = None) -> str:
        """LangChainLLM counterpart to run_trip_buddy_agent — same Trip Buddy prompt, different engine.

        Builds the identical Prompt (role, task, RAG context) as run_trip_buddy_agent,
        renders it via get_base_system_prompt(), then delegates to run_agent_2 which
        uses LangChainLLM + TOOLS_ANNOTATED. Compare output with run_trip_buddy_agent
        to see that both engines produce the same result — only the SDK plumbing differs.
        """
        from gen_ai_core.prompts.prompt import Prompt
        from demo_driver.demo_rag_concepts.demo_rag import (
            index_sample_trip_knowledge_base_src_doc_into_vector_db,
            top_k_retrieve_trip_chunk_from_vector_db,
        )
        # RAG retrieval — identical to run_trip_buddy_agent
        index_sample_trip_knowledge_base_src_doc_into_vector_db()
        retrieved_context = "\n\n".join(
            f"[S{r}] {chunk}"
            for r, chunk in enumerate(
                top_k_retrieve_trip_chunk_from_vector_db(user_question_query, where={"topic": "money"}),
                start=1,
            )
        )

        # Build the same SYSTEM + USER Prompt as run_trip_buddy_agent, then render it into the two
        # string arguments that run_agent_2 expects: system_prompt + user_question.
        # get_base_system_prompt() folds role + task + rag_context into one system string.
        prompt = Prompt(
            role="You are Trip Buddy, a cheerful trip planner for groups of friends travelling from Bengaluru.",
            task=(
                "When the user asks about a trip:\n"
                "1. Use fetch_place to fetch the place's prices.\n"
                "2. Use compute_trip_cost for exact arithmetic (never do the maths yourself)\n"
                "3. Give a clear answer: can they afford it, cost per person, and 1-2 useful tips\n"
                "If the number of friends or nights is missing, ask for it before calculating.\n"
                "When the user asks to list places, call list_destinations."
            ),
            rag_context=f"If the answer is not in the given context, say you don't know.\n Travel notebook (use this for tips and warnings):\n{retrieved_context}",
            user_query=user_question_query,
            recalled_long_term_mem = self.ltm.recall(user_question_query) # Long Term Memory
        )

        # Delegate to run_agent_2 — LangChainLLM + TOOLS_ANNOTATED multi-round loop.
        # get_base_system_prompt() folds role + task + rag_context into the system string
        # that run_agent_2 wraps in a SystemMessage internally.
        session_mem = session_mem or []
        return self.run_agent_2(
            user_question=prompt.user_query,
            system_prompt=prompt.get_base_system_prompt(),
            session_mem = session_mem
        )

    def run_trip_buddy_agent_2_with_session_mem(self, user_question_query: str, session_mem: list):
        """Send a message. `session_mem` is the short-term memory."""
        session_mem = session_mem or []
        if not user_question_query.strip():
            return session_mem
        try:
            response = self.run_trip_buddy_agent_2(user_question_query, session_mem)
        except Exception as e:
            response = f"Something went wrong: {e}"
        return session_mem + [{"role": "user", "content": user_question_query}, {"role": "assistant", "content": response}]

    def save_session_to_ltm(self, messages: list[dict]) -> tuple[list[MemoryItem], list[dict]]:
        """The whole pipeline, run when a chat ends: short-term messages → long-term memory."""
        from gen_ai_core.agents.memory.agent_memory import extract_memories
        extractor_llm = LangChainLLM()
        if not messages:
            return [], []
        items = extract_memories(messages, self.ltm, extractor_llm)
        return items, self.ltm.store_memories(items)

    def clear_long_term_mem(self):
        self.ltm.forget_everything()
        return "All long-term memory deleted.", ltm.as_markdown()
