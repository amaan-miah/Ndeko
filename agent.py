"""LangGraph multi-agent for Ndeko.

Graph shape:

    START
      |
      v
    supervisor ──┬─> site_context ─┐
                 ├─> sop_search ───┤
                 ├─> meter_analysis┤
                 └─> recommendation ─> tts ─> END
                              ^
                              └── re-enters supervisor after each
                                  specialist completes

The supervisor reads the state and emits a `next_action` string that the
conditional edge uses to route. Each specialist writes its slice of the
state and yields back to the supervisor.
"""

import os
import sys
from typing import Any, TypedDict

from dotenv import load_dotenv

# Load env BEFORE importing modules that read env at import time, so that
# LangSmith tracing picks up the project name from .env.
load_dotenv()

# Set LangSmith tracing env at module load (LangChain reads these globally).
for _var in (
    "LANGCHAIN_TRACING_V2",
    "LANGCHAIN_PROJECT",
    "LANGSMITH_API_KEY",
    "LANGCHAIN_API_KEY",
):
    _val = os.getenv(_var)
    if _val:
        os.environ[_var] = _val

# Mirror LANGSMITH_API_KEY to LANGCHAIN_API_KEY because LangChain reads the
# latter while users tend to set the former.
if os.getenv("LANGSMITH_API_KEY") and not os.getenv("LANGCHAIN_API_KEY"):
    os.environ["LANGCHAIN_API_KEY"] = os.environ["LANGSMITH_API_KEY"]

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from db import agent_sessions_collection
from prompts import RECOMMENDATION_PROMPT, SUPERVISOR_PROMPT
from tools import analyze_meter_reading, fetch_site_context, search_manuals

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")

RECOMMENDATION_AUDIO_PATH = "recommendation.mp3"


def _build_llm() -> ChatAnthropic:
    if not ANTHROPIC_API_KEY:
        print("ERROR: ANTHROPIC_API_KEY is not set in .env", file=sys.stderr)
        sys.exit(1)
    return ChatAnthropic(
        model=ANTHROPIC_MODEL,
        api_key=ANTHROPIC_API_KEY,
        temperature=0.2,
    )


llm = _build_llm()


class AgentState(TypedDict, total=False):
    messages: list
    site_id: str
    current_load_kw: float
    site_context: dict
    relevant_sops: list
    meter_analysis: dict
    final_recommendation: str
    next_action: str


VALID_ACTIONS = {
    "fetch_site_context",
    "search_manuals",
    "analyze_meter",
    "recommend",
}


def supervisor_node(state: AgentState) -> dict[str, Any]:
    """LLM-driven router. Picks the next specialist based on what's missing."""
    has_site_context = bool(state.get("site_context"))
    has_sops = bool(state.get("relevant_sops"))
    has_meter = bool(state.get("meter_analysis"))

    # Deterministic fallback: if all three are present, recommend.
    if has_site_context and has_sops and has_meter:
        return {"next_action": "recommend"}

    prompt = SUPERVISOR_PROMPT.format(
        has_site_context=has_site_context,
        has_sops=has_sops,
        has_meter=has_meter,
    )

    response = llm.invoke(
        [SystemMessage(content=prompt), HumanMessage(content="What is the next_action?")]
    )
    raw = response.content.strip().strip('"').strip("'").lower()

    # Map common LLM verbosity back to the expected token.
    for action in VALID_ACTIONS:
        if action in raw:
            return {"next_action": action}

    # Heuristic fallback if the LLM produces something unexpected.
    if not has_site_context:
        return {"next_action": "fetch_site_context"}
    if not has_sops:
        return {"next_action": "search_manuals"}
    if not has_meter:
        return {"next_action": "analyze_meter"}
    return {"next_action": "recommend"}


def site_context_node(state: AgentState) -> dict[str, Any]:
    site_id = state.get("site_id", "")
    site = fetch_site_context(site_id)
    return {"site_context": site}


def sop_search_node(state: AgentState) -> dict[str, Any]:
    site_context = state.get("site_context") or {}
    site_name = site_context.get("name", "")
    query = (
        f"Site {site_name} reports current load {state.get('current_load_kw')} kW "
        f"against baseline {site_context.get('baseline_load_kw')} kW. "
        f"Diagnose possible overload, unauthorized load, or hybrid bypass."
    )
    sops = search_manuals(query, top_k=3)
    return {"relevant_sops": sops}


def meter_analysis_node(state: AgentState) -> dict[str, Any]:
    site_context = state.get("site_context") or {}
    current = float(state.get("current_load_kw", 0.0))
    baseline = float(site_context.get("baseline_load_kw", 0.0) or 1.0)
    analysis = analyze_meter_reading(current, baseline)
    return {"meter_analysis": analysis}


def recommendation_node(state: AgentState) -> dict[str, Any]:
    site_context = state.get("site_context") or {}
    sops = state.get("relevant_sops") or []
    meter = state.get("meter_analysis") or {}

    sop_blob = "\n\n".join(
        f"[SOP {i+1}] {sop.get('title')}\n{sop.get('content')}"
        for i, sop in enumerate(sops)
    )

    user_block = (
        f"SITE CONTEXT:\n"
        f"  name: {site_context.get('name')}\n"
        f"  location: {site_context.get('location')}\n"
        f"  baseline_load_kw: {site_context.get('baseline_load_kw')}\n"
        f"  authorized_load_kw: {site_context.get('authorized_load_kw')}\n"
        f"  equipment: {site_context.get('equipment')}\n"
        f"  recent_maintenance: {site_context.get('maintenance_history')}\n\n"
        f"METER ANALYSIS:\n{meter}\n\n"
        f"RETRIEVED SOPs:\n{sop_blob}\n"
    )

    response = llm.invoke(
        [
            SystemMessage(content=RECOMMENDATION_PROMPT),
            HumanMessage(content=user_block),
        ]
    )
    return {"final_recommendation": response.content.strip()}


def tts_node(state: AgentState) -> dict[str, Any]:
    """Convert the final recommendation to speech via ElevenLabs."""
    text = state.get("final_recommendation", "")
    if not text:
        return {}

    if not ELEVENLABS_API_KEY:
        print("WARNING: ELEVENLABS_API_KEY not set; skipping TTS.", file=sys.stderr)
        return {}

    try:
        from elevenlabs.client import ElevenLabs

        client = ElevenLabs(api_key=ELEVENLABS_API_KEY)
        audio_iter = client.text_to_speech.convert(
            text=text,
            voice_id="JBFqnCBsd6RMkjVDRZzb",  # Rachel-equivalent default
            model_id="eleven_multilingual_v2",
            output_format="mp3_44100_128",
        )
        with open(RECOMMENDATION_AUDIO_PATH, "wb") as f:
            for chunk in audio_iter:
                if chunk:
                    f.write(chunk)
    except Exception as e:  # noqa: BLE001 — TTS failure must not break diagnosis
        print(f"WARNING: TTS generation failed: {e}", file=sys.stderr)
    return {}


def _route_from_supervisor(state: AgentState) -> str:
    action = state.get("next_action", "recommend")
    mapping = {
        "fetch_site_context": "site_context",
        "search_manuals": "sop_search",
        "analyze_meter": "meter_analysis",
        "recommend": "recommendation",
    }
    return mapping.get(action, "recommendation")


def _build_checkpointer():
    """Return a MongoDBSaver if the optional dep is available; else None."""
    try:
        from langgraph.checkpoint.mongodb import MongoDBSaver

        return MongoDBSaver(agent_sessions_collection.database)
    except Exception as e:  # noqa: BLE001
        print(
            f"NOTE: MongoDB checkpointer unavailable ({e}); running without checkpoints.",
            file=sys.stderr,
        )
        return None


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("supervisor", supervisor_node)
    graph.add_node("site_context", site_context_node)
    graph.add_node("sop_search", sop_search_node)
    graph.add_node("meter_analysis", meter_analysis_node)
    graph.add_node("recommendation", recommendation_node)
    graph.add_node("tts", tts_node)

    graph.add_edge(START, "supervisor")

    graph.add_conditional_edges(
        "supervisor",
        _route_from_supervisor,
        {
            "site_context": "site_context",
            "sop_search": "sop_search",
            "meter_analysis": "meter_analysis",
            "recommendation": "recommendation",
        },
    )

    # After each specialist, return to the supervisor to decide what's next.
    graph.add_edge("site_context", "supervisor")
    graph.add_edge("sop_search", "supervisor")
    graph.add_edge("meter_analysis", "supervisor")

    graph.add_edge("recommendation", "tts")
    graph.add_edge("tts", END)

    checkpointer = _build_checkpointer()
    if checkpointer is not None:
        return graph.compile(checkpointer=checkpointer)
    return graph.compile()


# Compiled at import time so callers (api.py) can reuse it.
compiled_graph = build_graph()


def run_diagnosis(site_id: str, current_load_kw: float, thread_id: str | None = None) -> dict:
    """Run the agent end-to-end and return the final state."""
    initial: AgentState = {
        "messages": [],
        "site_id": site_id,
        "current_load_kw": float(current_load_kw),
    }
    config = {"configurable": {"thread_id": thread_id or f"diagnose-{site_id}"}}
    final_state = compiled_graph.invoke(initial, config=config)
    return final_state


if __name__ == "__main__":
    result = run_diagnosis("NDK-001", 17.5)
    print("\n=== FINAL RECOMMENDATION ===")
    print(result.get("final_recommendation"))
