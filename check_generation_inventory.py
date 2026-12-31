
import pandas as pd
from pathlib import Path

ROOT = Path("Dialogue_Summarization")

development = pd.read_csv(
    ROOT / "data" / "development_pool_15114.csv"
)

# Existing summary files that may contain generated candidates
files = [
    ROOT / "silver_summaries" / "production_pilot_batch_01_100.csv",
    ROOT / "silver_summaries" / "production_pilot_batch_02_1000.csv",
    ROOT / "silver_summaries" / "silver_summaries_master.csv",
]

existing_ids = set()

print("=" * 65)
print("EXISTING SUMMARY INVENTORY")
print("=" * 65)

for file in files:
    if not file.exists():
        print(f"[MISSING] {file.name}")
        continue

    df = pd.read_csv(file)

    if "conversation_id" not in df.columns:
        print(f"[SKIPPED] No conversation_id: {file.name}")
        continue

    ids = set(df["conversation_id"].dropna().astype(str))
    existing_ids.update(ids)

    print(f"{file.name}: {len(df)} rows, {len(ids)} unique IDs")

development_ids = set(
    development["conversation_id"].astype(str)
)

already_covered = development_ids.intersection(existing_ids)
remaining = development_ids - existing_ids

print("\n" + "=" * 65)
print("GENERATION INVENTORY")
print("=" * 65)

print("Development conversations:", len(development_ids))
print("Already covered:", len(already_covered))
print("Remaining conversations:", len(remaining))

print("\nGold evaluation IDs in development pool:",
      len(
          development_ids.intersection(
              set(pd.read_csv(
                  ROOT / "data" / "gold_evaluation_150.csv"
              )["conversation_id"].astype(str))
          )
      )
)

print("\nNo files have been modified.")
