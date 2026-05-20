# Ndeko — Telecom Field Agent

## What it does

Ndeko is a voice-first multi-agent AI system that helps telecom field engineers
diagnose remote site failures. A user picks a site and reports the current load
in kilowatts through a simple web UI; the agent then orchestrates several
specialist nodes to gather site context from MongoDB, retrieve relevant standard
operating procedures via Atlas Vector Search, analyze the meter reading against
the site baseline, and produce a single actionable recommendation.

The recommendation is rendered to speech with ElevenLabs so an engineer working
under a tower or inside a noisy generator shelter can listen to it hands-free.
The whole flow is implemented as a LangGraph state machine, traced end-to-end
through LangSmith, with session checkpoints persisted to MongoDB so any run can
be resumed or audited later.

## Architecture

```
                ┌──────────────────────────┐
                │   Browser (frontend/)    │
                └────────────┬─────────────┘
                             │ POST /diagnose
                             ▼
                     ┌────────────────┐
                     │    FastAPI     │  (api.py)
                     └────────┬───────┘
                              │ invoke(state)
                              ▼
            ┌─────────────────────────────────────┐
            │           LangGraph Agent           │
            │              (agent.py)             │
            │                                     │
            │            ┌─────────────┐          │
            │   START ──▶│ supervisor  │◀──┐      │
            │            └──────┬──────┘   │      │
            │     ┌─────────────┼──────┐   │      │
            │     ▼             ▼      ▼   │      │
            │ site_context  sop_search  meter     │
            │  _node         _node      _analysis │
            │     └─────────────┼──────┘   │      │
            │                   └──────────┘      │
            │                   ▼                 │
            │           ┌──────────────┐          │
            │           │recommendation│          │
            │           │    _node     │          │
            │           └──────┬───────┘          │
            │                  ▼                  │
            │           ┌──────────────┐          │
            │           │   tts_node   │──▶ END   │
            │           └──────────────┘          │
            └──────┬───────────────┬──────────┬───┘
                   │               │          │
                   ▼               ▼          ▼
           ┌──────────────┐ ┌─────────────┐ ┌───────────┐
           │ MongoDB      │ │  LangSmith  │ │ElevenLabs │
           │ Atlas        │ │  tracing    │ │  TTS      │
           │ (sites,      │ │             │ │           │
           │  manuals,    │ │             │ │           │
           │  sessions)   │ │             │ │           │
           └──────────────┘ └─────────────┘ └───────────┘
```

## Architectural decisions

- **LangGraph over a basic LangChain chain.** A linear chain cannot express the
  stateful, multi-specialist workflow this problem requires (a supervisor that
  re-routes after each specialist completes). LangGraph gives us an explicit
  state schema, conditional edges, checkpointing, and free LangSmith spans per
  node. The cost is more boilerplate; the win is debuggability when a node
  misbehaves in production.
- **MongoDB Atlas as a single store instead of Pinecone + Redis + PostgreSQL.**
  Atlas Vector Search covers our retrieval needs, document collections cover
  site/equipment metadata, and `langgraph-checkpoint-mongodb` covers session
  state. Operating one cluster instead of three services collapses the auth,
  networking, and backup surface area. The tradeoff is that Atlas Vector Search
  is less feature-dense than Pinecone for very large corpora — fine at our
  scale, would revisit at >10M vectors.
- **Fireworks AI for cost-controlled inference.** LLaMA 3.1 70B via Fireworks
  is roughly an order of magnitude cheaper than frontier proprietary models at
  comparable quality for our routing and summarization tasks. We pay for that
  with slightly lower instruction-following reliability, which we backstop with
  deterministic fallback logic in the supervisor router.
- **LangSmith for production observability.** Per-node traces, prompt
  versioning, and dataset-based regression evals are non-negotiable once the
  agent runs against real sites. The alternative — stitching together
  homegrown logs — costs more engineer-time than the LangSmith subscription.

## Setup

1. Install deps:
   ```
   pip install -r requirements.txt
   ```
2. Fill in `.env` (copy from `.env.example`).
3. Seed MongoDB and embed the SOP corpus:
   ```
   python ingest.py
   ```
4. Create the vector search index in the Atlas UI using the JSON that
   `ingest.py` prints. Database `ndeko`, collection `manuals`, index name
   `vector_index`, index type **Vector Search**.
5. Start the API + UI:
   ```
   uvicorn api:app --reload
   ```
   Then open <http://localhost:8000/>.

## What I would add next

- A proper evals harness (LangSmith datasets + scheduled regressions, plus
  LLM-as-judge for the recommendation node — not just keyword checks).
- Terraform for AWS deployment: ECS Fargate for the API, a private VPC peering
  to Atlas, Secrets Manager for the keys currently in `.env`.
- Streaming responses from the recommendation node so the UI shows tokens as
  they generate, and TTS that starts speaking before the full text is done.
