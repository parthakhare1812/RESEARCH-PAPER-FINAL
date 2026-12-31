
import pandas as pd
from pathlib import Path

ROOT = Path("Dialogue_Summarization")

development = pd.read_csv(
    ROOT / "data" / "development_pool_15114.csv"
)

# Only inspect files that may contain existing silver summaries.
patterns = [
    "data/silver_summary_review_batch_*.csv",
    "data/silver_summary_pilot*.csv",
    "silver_summaries/production_pilot_batch_*.csv",
    "silver_summaries/silver_summaries_master.csv",
]

summary_ids = set()
gold_ids = set(
    pd.read_csv(ROOT / "data" / "gold_evaluation_150.csv")[
        "conversation_id"
    ].astype(str)
)

print("=" * 75)
print("COMPLETE SILVER-SUMMARY INVENTORY")
print("=" * 75)

for pattern in patterns:
    for file in sorted(ROOT.glob(pattern)):
        df = pd.read_csv(file)

        if "conversation_id" not in df.columns:
            continue

        # Identify files that actually contain a summary column.
        summary_columns = [
            c for c in [
                "generated_summary",
                "candidate_summary",
                "final_summary",
                "summary"
            ]
            if c in df.columns
        ]

        if not summary_columns:
            continue

        valid_ids = set()

        for column in summary_columns:
            valid = df[column].notna() & (
                df[column].astype(str).str.strip() != ""
            )
            valid_ids.update(
                df.loc[valid, "conversation_id"].astype(str)
            )

        summary_ids.update(valid_ids)

        print(f"\n{file.relative_to(ROOT)}")
        print("Rows:", len(df))
        print("Summary columns:", summary_columns)
        print("IDs with summaries:", len(valid_ids))

development_ids = set(
    development["conversation_id"].astype(str)
)

covered = development_ids.intersection(summary_ids)
remaining = development_ids - summary_ids
gold_overlap = summary_ids.intersection(gold_ids)

print("\n" + "=" * 75)
print("FINAL INVENTORY")
print("=" * 75)
print("Development conversations:", len(development_ids))
print("Already have summary candidates:", len(covered))
print("Remaining without summaries:", len(remaining))
print("Gold IDs in existing silver files:", len(gold_overlap))

print("\nNo files have been modified.")
