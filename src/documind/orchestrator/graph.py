"""Build the bounded LangGraph workflow.

classify_intent ─┬─> rewrite_query -> retrieve -> synthesize -> verify ─┬─> END
                 ├─> ask_clarification -> END                           ├─> rewrite_query (retrieval retry)
                 └─> refuse -> END                                      └─> no_answer -> END
"""

from langgraph.graph import END, START, StateGraph

from documind.orchestrator.nodes import NodeDeps, make_nodes
from documind.orchestrator.state import AgentState


def build_graph(deps: NodeDeps, checkpointer=None):
    nodes = make_nodes(deps)
    g = StateGraph(AgentState)

    g.add_node("classify_intent", nodes["classify_intent"])
    g.add_node("rewrite_query", nodes["rewrite_query"])
    g.add_node("retrieve", nodes["retrieve"])
    g.add_node("synthesize", nodes["synthesize"])
    g.add_node("verify", nodes["verify"])
    g.add_node("ask_clarification", nodes["ask_clarification"])
    g.add_node("refuse", nodes["refuse"])
    g.add_node("no_answer", nodes["no_answer"])

    g.add_edge(START, "classify_intent")
    g.add_conditional_edges("classify_intent", nodes["route_intent"])
    g.add_edge("rewrite_query", "retrieve")
    g.add_conditional_edges("retrieve", lambda state: "synthesize" if state.get("chunks") else "no_answer")
    g.add_edge("synthesize", "verify")
    g.add_conditional_edges(
        "verify",
        nodes["route_verify"],
        {"end": END, "rewrite_query": "rewrite_query", "no_answer": "no_answer"},
    )
    g.add_edge("ask_clarification", END)
    g.add_edge("refuse", END)
    g.add_edge("no_answer", END)

    return g.compile(checkpointer=checkpointer)
