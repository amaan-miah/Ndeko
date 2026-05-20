"""MongoDB Atlas connection for Ndeko.

Exposes three collections used across the project:
    - sites_collection: per-site metadata and history
    - manuals_collection: SOP documents with vector embeddings
    - agent_sessions_collection: LangGraph checkpoints
"""

import os
import sys
import certifi
from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI")
if not MONGODB_URI:
    print("ERROR: MONGODB_URI is not set in .env", file=sys.stderr)
    sys.exit(1)

DB_NAME = "ndeko"

client = MongoClient(MONGODB_URI, tlsCAFile=certifi.where())

try:
    client.admin.command("ping")
    print("Connected to MongoDB")
except ConnectionFailure as e:
    print(f"ERROR: MongoDB connection failed: {e}", file=sys.stderr)
    sys.exit(1)

db = client[DB_NAME]

sites_collection = db["sites"]
manuals_collection = db["manuals"]
agent_sessions_collection = db["agent_sessions"]
