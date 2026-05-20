"""Synthetic telecom SOP and site data ingestion.

Generates fully synthetic seed data for sites and SOP manuals, embeds the
manuals using Google Gemini embeddings, and writes everything to MongoDB.

Run:
    python ingest.py

After running, paste the printed JSON into the MongoDB Atlas UI to create
the vector search index used by tools.search_manuals.
"""

import json
import os
import sys
import time
from datetime import datetime, timezone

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


SITES = [
    {
        "site_id": "NDK-001",
        "name": "Kibera Tower Alpha",
        "location": "Nairobi, Kenya",
        "baseline_load_kw": 12.5,
        "authorized_load_kw": 15.0,
        "equipment": [
            {"type": "BTS", "model": "Huawei BTS3900", "rated_kw": 4.5},
            {"type": "Microwave Link", "model": "Ericsson MINI-LINK 6352", "rated_kw": 1.2},
            {"type": "Rectifier", "model": "Eltek Flatpack2 48/2000", "rated_kw": 2.0},
            {"type": "HVAC", "model": "Stulz CyberAir 3", "rated_kw": 3.5},
            {"type": "Battery Bank", "model": "Narada 48NPFC100", "rated_kw": 1.3},
        ],
        "maintenance_history": [
            {"date": "2025-11-12", "event": "Quarterly preventive maintenance"},
            {"date": "2025-12-04", "event": "Replaced failing rectifier module 3"},
            {"date": "2026-02-18", "event": "HVAC compressor coil cleaning"},
        ],
    },
    {
        "site_id": "NDK-002",
        "name": "Lagos Mainland Hub",
        "location": "Lagos, Nigeria",
        "baseline_load_kw": 18.0,
        "authorized_load_kw": 22.0,
        "equipment": [
            {"type": "BTS", "model": "Nokia AirScale", "rated_kw": 5.0},
            {"type": "Diesel Generator", "model": "Cummins C33D5", "rated_kw": 26.4},
            {"type": "Hybrid Controller", "model": "Eltek Smartpack S", "rated_kw": 0.5},
            {"type": "Rectifier", "model": "Delta DPR 48/3000", "rated_kw": 3.0},
            {"type": "Battery Bank", "model": "Trojan L16P-AC", "rated_kw": 2.0},
            {"type": "Solar Array", "model": "JinkoSolar Tiger 540W x40", "rated_kw": 21.6},
        ],
        "maintenance_history": [
            {"date": "2025-09-22", "event": "Generator 250-hour service"},
            {"date": "2026-01-10", "event": "Solar array panel cleaning + MPPT recalibration"},
            {"date": "2026-04-02", "event": "Battery bank capacity test, 91% retention"},
        ],
    },
    {
        "site_id": "NDK-003",
        "name": "Kampala Ridge Relay",
        "location": "Kampala, Uganda",
        "baseline_load_kw": 8.2,
        "authorized_load_kw": 10.5,
        "equipment": [
            {"type": "BTS", "model": "ZTE BS8908", "rated_kw": 3.2},
            {"type": "Microwave Link", "model": "Ceragon IP-20C", "rated_kw": 0.9},
            {"type": "Rectifier", "model": "Vertiv NetSure 731", "rated_kw": 1.8},
            {"type": "Battery Bank", "model": "Shoto FT48100S", "rated_kw": 1.5},
            {"type": "Solar Array", "model": "Canadian Solar HiKu 450W x18", "rated_kw": 8.1},
        ],
        "maintenance_history": [
            {"date": "2025-10-30", "event": "Microwave link realignment after storm"},
            {"date": "2026-03-15", "event": "Replaced two battery strings"},
        ],
    },
]


SOP_MANUALS = [
    {
        "title": "Generator Overload Response Procedure",
        "site_type": "hybrid",
        "keywords": ["generator", "overload", "diesel", "load shedding", "alarm"],
        "content": (
            "When the diesel generator reports a sustained load greater than 85 percent of its rated "
            "kilowatt output for more than ninety seconds, the field engineer must initiate the overload "
            "response sequence. Begin by acknowledging the alarm on the local hybrid controller and "
            "logging the timestamp, current load, fuel level, and ambient temperature. Next, identify "
            "and isolate any non-critical loads such as auxiliary lighting, secondary HVAC, or visiting "
            "engineer workstations. If load remains above the 85 percent threshold, transfer half of the "
            "telecom payload to the battery bank by manually engaging the hybrid bypass on the rectifier "
            "shelf. Monitor exhaust gas temperature; if it exceeds 540 degrees Celsius, perform a "
            "controlled shutdown after ensuring battery autonomy of at least four hours. Document the "
            "incident in the maintenance log and escalate to the regional NOC if root cause is "
            "unidentified within thirty minutes. Do not attempt to reset the generator controller more "
            "than twice in a single visit; a third reset attempt requires NOC authorization."
        ),
    },
    {
        "title": "Battery Charging Fault Diagnostic Procedure",
        "site_type": "all",
        "keywords": ["battery", "charging", "rectifier", "voltage", "float", "boost"],
        "content": (
            "A battery charging fault is indicated by a sustained float voltage deviation of more than "
            "0.3 volts per cell across any string, or by a rectifier reporting current limit while the "
            "bank is below 90 percent state of charge. Begin diagnosis by measuring the open circuit "
            "voltage of each string individually after isolating it from the bus for at least ten minutes. "
            "Compare the measurement against the manufacturer's specification at the recorded ambient "
            "temperature, applying the correction factor of negative three millivolts per cell per degree "
            "Celsius above twenty five degrees. If a single string deviates by more than five percent, "
            "isolate it for capacity testing. Inspect the rectifier output filters for swelling or "
            "discoloration that would indicate ripple current outside specification. Verify the temperature "
            "compensation probe is bonded to the center cell of the bank and reading within two degrees "
            "of the bank average. If all measurements are within specification but the fault persists, "
            "replace the rectifier control card before condemning the battery bank."
        ),
    },
    {
        "title": "Unauthorized Load Detection and Mitigation",
        "site_type": "all",
        "keywords": ["unauthorized", "load", "theft", "tampering", "meter", "baseline"],
        "content": (
            "Unauthorized load is defined as any sustained current draw exceeding the site authorized "
            "load envelope without a corresponding work order, or any equipment connected to the AC or "
            "DC bus that does not appear on the site equipment manifest. When the current meter shows a "
            "load greater than 110 percent of baseline for more than fifteen consecutive minutes without "
            "scheduled activity, treat the event as suspected unauthorized load. Field engineers must "
            "perform a clamp meter survey of every distribution feeder, beginning with the AC distribution "
            "panel and proceeding to DC takeoff points, recording the current at each branch. Compare each "
            "branch reading against the equipment manifest. Any branch carrying more current than its "
            "registered equipment can draw at full rating must be physically traced. Photograph all "
            "non-manifest equipment, capture serial numbers, and disconnect at the source breaker rather "
            "than at the load. Submit a tamper report within four hours and request a follow up site audit."
        ),
    },
    {
        "title": "Hybrid Controller Bypass Prevention",
        "site_type": "hybrid",
        "keywords": ["hybrid", "controller", "bypass", "renewable", "solar", "diesel runtime"],
        "content": (
            "The hybrid controller is the single source of truth for renewable utilization and diesel "
            "generator runtime at hybrid sites. A bypass of the controller, whether intentional or "
            "incidental, forces the site into pure diesel operation and increases fuel consumption by "
            "between forty and seventy percent depending on solar capacity. The most common bypass modes "
            "are manual override switches left engaged after maintenance, a failed contactor welded "
            "closed, and operators wiring the generator output directly to the rectifier bus during "
            "troubleshooting. To prevent bypass, the field engineer must verify on every visit that all "
            "manual override switches on the hybrid controller are in the automatic position, that the "
            "transfer contactor cycles cleanly when commanded, and that no temporary jumpers exist "
            "between the generator output and the rectifier input bus. Any temporary wiring discovered "
            "must be removed before the visit ends, and the discovery logged with photographs. Operators "
            "must not be left alone with the hybrid controller during a bypass condition."
        ),
    },
    {
        "title": "Fuel Efficiency Restoration Procedure",
        "site_type": "hybrid",
        "keywords": ["fuel", "efficiency", "generator", "consumption", "kwh", "tuning"],
        "content": (
            "A fuel efficiency degradation event is declared when the site fuel consumption per kilowatt "
            "hour delivered to the telecom payload exceeds the rolling thirty day baseline by more than "
            "fifteen percent. The restoration procedure starts with verification of the energy meter "
            "calibration; an under reading meter will create a false positive. Next, confirm that the "
            "renewable sources are contributing their expected share of the daily energy budget by "
            "reviewing the hybrid controller logs for the previous seven days. If solar contribution is "
            "below seventy percent of the seasonal expected value, inspect the solar array for shading, "
            "soiling, and series string disconnection. If the diesel generator is operating outside its "
            "sweet spot of sixty to eighty percent load, reconfigure the hybrid controller dispatch "
            "thresholds to consolidate runtime into longer, higher load sessions. Finally, inspect the "
            "fuel return line for leakage and the fuel filter for restriction. Restore the site to "
            "service only after a four hour verification window confirms efficiency within five percent "
            "of baseline."
        ),
    },
    {
        "title": "Emergency Site Shutdown Procedure",
        "site_type": "all",
        "keywords": ["emergency", "shutdown", "fire", "flood", "safety", "isolation"],
        "content": (
            "Emergency site shutdown is invoked when there is an immediate risk to personnel safety, "
            "structural integrity, or to grid and battery assets that cannot be mitigated by local "
            "intervention. Examples include visible smoke from the generator enclosure, water ingress at "
            "the rectifier shelf, audible arcing from the AC distribution panel, or a battery thermal "
            "runaway indicated by case temperatures above seventy degrees Celsius. The shutdown order is "
            "strict and must be followed precisely. First, evacuate all personnel to the designated "
            "muster point outside the site fence. Second, isolate the AC mains at the utility breaker "
            "and place a lock and tag. Third, shut down the diesel generator at its local emergency stop. "
            "Fourth, open the main DC distribution breaker on the battery bank, but only after confirming "
            "that no critical traffic is in progress and that the NOC has acknowledged a planned outage. "
            "Fifth, notify the regional duty manager by voice. Do not re energize any system until a "
            "qualified engineer has inspected the affected hardware in daylight and issued a written "
            "clearance to restart."
        ),
    },
]


def embed_text(text: str) -> list[float]:
    """Call Gemini to produce an embedding vector for the given text."""
    result = genai.embed_content(
        model=EMBEDDING_MODEL,
        content=text,
        task_type="retrieval_document",
        output_dimensionality=EMBEDDING_DIM,
    )
    return result["embedding"]


def seed_sites() -> None:
    print(f"Wiping existing sites: {sites_collection.count_documents({})}")
    sites_collection.delete_many({})
    sites_collection.insert_many(SITES)
    print(f"Inserted {len(SITES)} sites")


def seed_manuals() -> None:
    print(f"Wiping existing manuals: {manuals_collection.count_documents({})}")
    manuals_collection.delete_many({})

    for i, manual in enumerate(SOP_MANUALS, start=1):
        text = f"{manual['title']}\n\n{manual['content']}"
        print(f"  [{i}/{len(SOP_MANUALS)}] Embedding: {manual['title']}")
        embedding = embed_text(text)
        doc = {
            **manual,
            "embedding": embedding,
            "ingested_at": datetime.now(timezone.utc),
        }
        manuals_collection.insert_one(doc)
        time.sleep(0.2)

    print(f"Inserted {len(SOP_MANUALS)} manuals with embeddings")


VECTOR_INDEX_DEFINITION = {
    "fields": [
        {
            "type": "vector",
            "path": "embedding",
            "numDimensions": 768,
            "similarity": "cosine",
        }
    ]
}


def print_atlas_index_instructions() -> None:
    print()
    print("=" * 72)
    print("CREATE THIS VECTOR SEARCH INDEX IN MONGODB ATLAS")
    print("=" * 72)
    print(f"  Database:   ndeko")
    print(f"  Collection: manuals")
    print(f"  Index Name: vector_index")
    print(f"  Index Type: Vector Search (not Atlas Search)")
    print()
    print("JSON definition to paste:")
    print()
    print(json.dumps(VECTOR_INDEX_DEFINITION, indent=2))
    print("=" * 72)


def main() -> None:
    seed_sites()
    seed_manuals()
    print_atlas_index_instructions()
    print("\nIngestion complete.")


if __name__ == "__main__":
    main()
