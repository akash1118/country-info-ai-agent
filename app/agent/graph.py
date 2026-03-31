from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from app.agent.edges import route_after_intent
from app.agent.nodes.intent import intent_node
from app.agent.nodes.synthesize import synthesize_node
from app.agent.nodes.tool_invoke import tool_invoke_node
from app.agent.state import AgentState


def build_graph() -> Any:
    """Assemble and compile the country information agent graph."""
    builder: StateGraph = StateGraph(AgentState)

    # Register nodes
    builder.add_node("intent", intent_node)
    builder.add_node("tool_invoke", tool_invoke_node)
    builder.add_node("synthesize", synthesize_node)

    # Entry point
    builder.add_edge(START, "intent")

    # Conditional routing after intent extraction
    builder.add_conditional_edges(
        "intent",
        route_after_intent,
        {
            "tool_invoke": "tool_invoke",
            "synthesize": "synthesize",
        },
    )

    # Tool always feeds into synthesis (regardless of success/partial/error)
    builder.add_edge("tool_invoke", "synthesize")

    # Synthesis always terminates
    builder.add_edge("synthesize", END)

    return builder.compile()


# Module-level singleton — compiled once at application startup
_graph: Any = None


def get_graph() -> Any:
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph
