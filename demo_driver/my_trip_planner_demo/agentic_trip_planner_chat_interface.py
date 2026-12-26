# =============================================================================
#   Gradio chat interface — wraps ReActAgent.run_trip_buddy_agent
# =============================================================================
import gradio as gr

# ReActAgent.__init__ branches on the llm type:
#   RawLLM   → sets self.raw_tools from llm.get_tools(), skips LangChainLLM construction
#   default  → sets self.lc_tools + self.tool_map, constructs LangChainLLM
# Passing RawLLM(tools=TOOLS) triggers the RawLLM branch — TOOLS is the single
# source of truth; self.raw_tools is derived from it via llm.get_tools().
from gen_ai_core.agents.simple_react_agent import ReActAgent
from gen_ai_core.llm.raw_llm import RawLLM
from gen_ai_core.llm.langchain_llm import LangChainLLM
from capability.demo_tools import TOOLS, TOOLS_ANNOTATED

# Single shared instance — created once at module load.
# RawLLM branch: no LangChainLLM constructed, no TOOLS_ANNOTATED needed.
# _agent = ReActAgent(llm=RawLLM(tools=TOOLS), max_steps=20)
_agent = ReActAgent(llm=LangChainLLM(tools=TOOLS_ANNOTATED), max_steps=20)

# _agent is reused per chat message instead of _agent obj re-instantiation per message
def _trip_planner_chat_handler(message, _history):
    """Gradio calls this for every chat message. _history is unused (each question stands alone)."""
    try:
        # run_trip_buddy_agent only needs the user question — RAG retrieval
        # and prompt assembly happen inside the method.
        return _agent.run_trip_buddy_agent_2(message)
        # return _agent.run_trip_buddy_agent(message)
    except Exception as e:
        return (
            f"Something went wrong: {e}\n\n"
            "Try: *\"We are 4 friends with ₹12,000 each. Can we do Goa for 3 nights?\"*  \n"
            "Or: **list** to see all destinations."
        )

"""
Building SDK client for provider: groq
Raw LLM SDK: provider=groq  model=openai/gpt-oss-120b Vision model: qwen/qwen3.8-27b
Starting Trip Buddy...
* Running on local URL:  http://127.0.0.1:7860
* To create a public link, set `share=True` in `launch()`.
W1216 23:52:31.491000 59247 torch/distributed/elastic/multiprocessing/redirects.py:35] NOTE: Redirects are currently not supported in MacOs.
Loading weights: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 103/103 [00:00<00:00, 9082.02it/s]

----------------------------------------------------------------------------------------
  Embedding and storing documents in Vector DB
----------------------------------------------------------------------------------------
Trip Knowledge Base Collection has 14 documents

Building SDK client for provider: groq
Raw LLM SDK: provider=groq  model=openai/gpt-oss-120b Vision model: qwen/qwen3.8-27b
"""
def trip_planner_agent_demo_interface():
    """Build and launch the Gradio chat UI."""
    demo = gr.ChatInterface(
        fn=_trip_planner_chat_handler,
        title="Trip Buddy (DB + RAG + Tools)",
        description=(
            "Plan a trip with friends. The agent fetches prices from the DB, "
            "does exact maths with tools, and uses the travel notebook for tips.  \n"
            "Type **list** to see all destinations."
        ),
        examples=[
            "list",
            "We are 4 friends with ₹12,000 each. Can we do Goa for 3 nights?",
            "Is Manali a good idea in July?",
            "How much is Hampi for 5 friends, 2 nights?",
            "Which trips fit ₹8,000 each for 3 friends, 2 nights?",
        ],
    )
    demo.launch(debug=True)

# uv run --active python demo_driver/my_trip_planner_demo/agentic_trip_planner_chat_interface.py
if __name__ == "__main__":
    print("Starting Trip Buddy...")
    trip_planner_agent_demo_interface()



