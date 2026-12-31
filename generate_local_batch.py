
import time
import requests
import pandas as pd
from pathlib import Path

ROOT = Path("Dialogue_Summarization")

SOURCE = ROOT / "data" / "development_pool_15114.csv"
GOLD = ROOT / "data" / "gold_evaluation_150.csv"

OUTPUT_DIR = ROOT / "silver_summaries"
OUTPUT = OUTPUT_DIR / "local_qwen_batch_01_1000.csv"
MANIFEST = OUTPUT_DIR / "local_qwen_batch_01_manifest.csv"
TEMP_OUTPUT = OUTPUT_DIR / "local_qwen_batch_01_temp.csv"

MODEL = "qwen2.5:3b"
API_URL = "http://localhost:11434/api/generate"

MAX_RETRIES = 3
REQUEST_TIMEOUT = (15, 900)
RETRY_DELAY = 10

SUMMARY_PATTERNS = [
    "data/silver_summary_review_batch_*.csv",
    "data/silver_summary_pilot*.csv",
    "silver_summaries/production_pilot_batch_*.csv",
    "silver_summaries/silver_summaries_master.csv",
]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def save_checkpoint(results):
    df = pd.DataFrame(results)

    df.to_csv(
        TEMP_OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )

    TEMP_OUTPUT.replace(OUTPUT)


def get_existing_summary_ids():
    existing = set()

    for pattern in SUMMARY_PATTERNS:
        for file in ROOT.glob(pattern):
            df = pd.read_csv(file)

            if "conversation_id" not in df.columns:
                continue

            columns = [
                c for c in [
                    "generated_summary",
                    "candidate_summary",
                    "final_summary",
                    "summary"
                ]
                if c in df.columns
            ]

            for column in columns:
                valid = (
                    df[column].notna()
                    & df[column].astype(str).str.strip().ne("")
                )

                existing.update(
                    df.loc[valid, "conversation_id"].astype(str)
                )

    return existing


def generate_summary(conversation):
    prompt = f"""
You are a careful dialogue summarization assistant.

Summarize the following Hinglish conversation in clear, natural English.

Rules:
1. Use only information explicitly stated in the conversation.
2. Preserve the main topic, important facts, decisions and outcomes.
3. Do not invent details or make unsupported assumptions.
4. Preserve speaker roles and relationships accurately.
5. Distinguish suggestions from actual decisions.
6. Avoid repetition.
7. Write approximately 20-40 words.
8. Return only the summary.

CONVERSATION:
{conversation}

SUMMARY:
"""

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": 120
        }
    }

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.post(
                API_URL,
                json=payload,
                timeout=REQUEST_TIMEOUT
            )

            response.raise_for_status()

            result = response.json()
            summary = result.get("response", "").strip()

            if not summary:
                raise ValueError("Empty summary returned by model")

            return summary, result

        except requests.RequestException as error:
            print(
                f"Request error, attempt {attempt}/{MAX_RETRIES}:",
                error
            )

            if attempt == MAX_RETRIES:
                raise

            print(f"Retrying in {RETRY_DELAY} seconds...")
            time.sleep(RETRY_DELAY)

    raise RuntimeError("Generation failed after all retries")


# Load source datasets
development = pd.read_csv(SOURCE)
development["conversation_id"] = (
    development["conversation_id"].astype(str)
)

gold = pd.read_csv(GOLD)
gold_ids = set(gold["conversation_id"].astype(str))

development_ids = set(development["conversation_id"])

if development_ids.intersection(gold_ids):
    raise RuntimeError(
        "Gold evaluation IDs found in development pool. Stopping."
    )


# Load or create the fixed batch manifest
if not MANIFEST.exists():
    existing_ids = get_existing_summary_ids()

    remaining = development[
        ~development["conversation_id"].isin(existing_ids)
    ].copy()

    if len(remaining) < 1000:
        raise ValueError(
            f"Only {len(remaining)} conversations remain."
        )

    batch = remaining.head(1000)[
        ["conversation_id", "conversation", "num_turns", "language"]
    ]

    batch.to_csv(
        MANIFEST,
        index=False,
        encoding="utf-8-sig"
    )

    print("Created batch manifest:", len(batch))

else:
    batch = pd.read_csv(MANIFEST)
    batch["conversation_id"] = (
        batch["conversation_id"].astype(str)
    )

    print("Loaded existing batch manifest:", len(batch))


# Verify manifest safety
if batch["conversation_id"].duplicated().any():
    raise RuntimeError("Duplicate IDs found in batch manifest.")

if set(batch["conversation_id"]).intersection(gold_ids):
    raise RuntimeError("Gold IDs found in batch manifest.")


# Load existing checkpoint
if OUTPUT.exists():
    old_df = pd.read_csv(OUTPUT)

    if old_df["conversation_id"].astype(str).duplicated().any():
        raise RuntimeError("Duplicate IDs found in checkpoint.")

    results = old_df.to_dict("records")

else:
    results = []


# Only successful records count as completed
completed_ids = {
    str(row["conversation_id"])
    for row in results
    if row.get("generation_status") == "SUCCESS"
}

batch_ids = set(batch["conversation_id"])

if not set(
    str(row["conversation_id"]) for row in results
).issubset(batch_ids):
    raise RuntimeError("Checkpoint contains IDs outside the manifest.")


print("\n========== GENERATION STATUS ==========")
print("Model:", MODEL)
print("Batch size:", len(batch))
print("Already successful:", len(completed_ids))
print("Remaining:", len(batch) - len(completed_ids))
print("Checkpoint:", OUTPUT)


start_time = time.time()
attempted = 0

try:
    for _, row in batch.iterrows():

        conversation_id = str(row["conversation_id"])

        if conversation_id in completed_ids:
            continue

        print(
            f"\nProcessing {len(completed_ids) + 1}/{len(batch)}"
        )
        try:
            generation_start = time.time()

            summary, result = generate_summary(
                row["conversation"]
            )

            elapsed = round(
                time.time() - generation_start, 2
            )

            record = {
                "conversation_id": conversation_id,
                "conversation": row["conversation"],
                "generated_summary": summary,
                "generator_model": MODEL,
                "prompt_version": "local_production_v2",
                "generation_status": "SUCCESS",
                "generation_time_seconds": elapsed,
                "output_tokens": result.get("eval_count", 0),
                "word_count": len(summary.split()),
                "quality_flag": "PENDING_QUALITY_REVIEW",
                "human_review_status": "PENDING"
            }

            completed_ids.add(conversation_id)

            print("Generation time:", elapsed, "seconds")

        except requests.RequestException as error:
            print("Request failed:", error)

            record = {
                "conversation_id": conversation_id,
                "conversation": row["conversation"],
                "generated_summary": "",
                "generator_model": MODEL,
                "prompt_version": "local_production_v2",
                "generation_status": "FAILED",
                "generation_time_seconds": None,
                "output_tokens": 0,
                "word_count": 0,
                "quality_flag": "GENERATION_FAILED",
                "human_review_status": "PENDING"
            }

        except Exception as error:
            print("Generation error:", error)

            record = {
                "conversation_id": conversation_id,
                "conversation": row["conversation"],
                "generated_summary": "",
                "generator_model": MODEL,
                "prompt_version": "local_production_v2",
                "generation_status": "FAILED",
                "generation_time_seconds": None,
                "output_tokens": 0,
                "word_count": 0,
                "quality_flag": "GENERATION_FAILED",
                "human_review_status": "PENDING"
            }

        # Replace an older failed record, if present
        results = [
            r for r in results
            if str(r["conversation_id"]) != conversation_id
        ]

        results.append(record)

        # Save after every conversation
        save_checkpoint(results)

        attempted += 1

        print(
            f"Checkpoint saved. Successful: "
            f"{len(completed_ids)}/{len(batch)}"
        )

except KeyboardInterrupt:
    print("\n\nManual interruption detected.")
    print("Saving all completed work...")
    save_checkpoint(results)
    print("Checkpoint saved safely.")
    print("Run the same script again to resume.")


# Final report
save_checkpoint(results)

successful = sum(
    r["generation_status"] == "SUCCESS"
    for r in results
)

failed = sum(
    r["generation_status"] == "FAILED"
    for r in results
)

print("\n========== BATCH REPORT ==========")
print("Batch size:", len(batch))
print("Successful:", successful)
print("Failed:", failed)
print("Remaining:", len(batch) - successful)
print("New attempts this run:", attempted)
print(
    "Elapsed minutes:",
    round((time.time() - start_time) / 60, 2)
)
print("Output:", OUTPUT)
print("Manifest:", MANIFEST)
print("Human validation: PENDING")
