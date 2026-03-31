from __future__ import annotations

from app.agent.state import AgentState, ErrorCode


def route_after_intent(state: AgentState) -> str:
    """
    Route after the intent node.

    - If there's an unrecoverable error (no country found, off-topic),
      skip the API call and go straight to synthesis.
    - Otherwise (including ambiguous-but-recoverable), proceed to tool_invoke.
    """
    error = state.get("error")
    if error and not error["recoverable"]:
        return "synthesize"
    return "tool_invoke"
