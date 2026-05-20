"""Tool functions exposed to the LangGraph agent.

Each function is a single deterministic unit of work that the agent can
call. They are intentionally narrow: the graph composes them, not these
functions themselves.
"""

import os
import sys
from typing import Any

import google.generativeai as genai
from dotenv import load_dotenv

from db import sites_collection, manuals_collection

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    print("ERROR: GEMINI_API_KEY is not set in .env", file=sys.stderr)
    sys.exit(1)

genai.configure(api_key=GEMINI_API_KEY)

EMBEDDING_MODEL = "models/gemini-embedding-001"
EMBEDDING_DIM = 768
VECTOR_INDEX_NAME = "vector_index"


def fetch_site_context(site_id: str) -> dict[str, Any]:
    """Return the site document for site_id, or an error dict if not found."""
    site = sites_collection.find_one({"site_id": site_id}, {"_id": 0})
    if not site:
        return {"error": f"Site not found: {site_id}"}
    return site


def search_manuals(query: str, top_k: int = 3) -> list[dict[str, Any]]:
    """Vector search the manuals collection for SOPs relevant to the query."""
    embedding_response = genai.embed_content(
        model=EMBEDDING_MODEL,
        content=query,
        task_type="retrieval_query",
        output_dimensionality=EMBEDDING_DIM,
    )
    query_vector = embedding_response["embedding"]

    pipeline = [
        {
            "$vectorSearch": {
                "index": VECTOR_INDEX_NAME,
                "path": "embedding",
                "queryVector": query_vector,
                "numCandidates": 50,
                "limit": top_k,
            }
        },
        {
            "$project": {
                "_id": 0,
                "title": 1,
                "content": 1,
                "site_type": 1,
                "keywords": 1,
                "score": {"$meta": "vectorSearchScore"},
            }
        },
    ]

    return list(manuals_collection.aggregate(pipeline))


def analyze_meter_reading(
    current_load_kw: float, baseline_load_kw: float
) -> dict[str, Any]:
    """Compare current load to baseline and produce a structured analysis."""
    if baseline_load_kw <= 0:
        return {"error": "baseline_load_kw must be greater than zero"}

    excess_kw = current_load_kw - baseline_load_kw
    excess_pct = (excess_kw / baseline_load_kw) * 100.0
    unauthorized_likely = excess_pct > 10.0

    if unauthorized_likely:
        severity = "high" if excess_pct > 25.0 else "medium"
        recommendation = (
            f"Investigate suspected unauthorized load: current draw is "
            f"{excess_kw:.2f} kW ({excess_pct:.1f}%) above baseline. "
            f"Perform a clamp-meter survey of all distribution feeders before "
            f"taking any corrective action on the bus."
        )
    else:
        severity = "low"
        recommendation = (
            f"Load is within {excess_pct:.1f}% of baseline. No immediate "
            f"unauthorized-load investigation required. Monitor for the next "
            f"thirty minutes and log the reading."
        )

    return {
        "current_load_kw": current_load_kw,
        "baseline_load_kw": baseline_load_kw,
        "excess_kw": round(excess_kw, 2),
        "excess_pct": round(excess_pct, 2),
        "unauthorized_likely": unauthorized_likely,
        "severity": severity,
        "recommendation": recommendation,
    }
