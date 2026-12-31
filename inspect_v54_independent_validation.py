
import argparse
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent / "Dialogue_Summarization"
V54_FILE = BASE / "analysis" / "message_information_features_v5_4.csv"
REFERENCE_FILE = BASE / "analysis" / "v5_5_7_human_reference_evaluation_100.csv"

def main():
    parser = argparse.ArgumentParser(
        description="Inspect validation-pool statistics without displaying rows."
    )
    parser.add_argument(
        "--show-samples",
        action="store_true",
        help="display message records, identifiers, and surrounding context",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("V5.4 MESSAGE-LEVEL DATA INSPECTION")
    print("=" * 70)
    print("\n[1] Reading previous pilot conversation IDs...")
    reference = pd.read_csv(REFERENCE_FILE, usecols=["conversation_id"])
    old_ids = set(reference["conversation_id"].astype(str).unique())

    print("Previous pilot conversations:", len(old_ids))

    print("\n[2] Reading V5.4 message-level dataset...")
    data = pd.read_csv(V54_FILE, low_memory=False)

    print("Total rows:", len(data))
    print("Columns:")
    print(data.columns.tolist())

    required = ["conversation_id", "speaker", "message"]

    missing = [column for column in required if column not in data.columns]

    if missing:
        raise ValueError(f"Required columns missing: {missing}")

    data["conversation_id"] = data["conversation_id"].astype(str)

    print("\n[3] Conversation statistics")
    print("Unique conversations:", data["conversation_id"].nunique())
    print("Unique speakers:", data["speaker"].nunique())

    print("\n[4] Previous pilot overlap")
    overlap = set(data["conversation_id"].unique()) & old_ids
    print("Overlapping conversations:", len(overlap))

    fresh = data[~data["conversation_id"].isin(old_ids)].copy()

    print("\n[5] Fresh message pool")
    print("Fresh conversations:", fresh["conversation_id"].nunique())
    print("Fresh messages:", len(fresh))

    if args.show_samples:
        print("\n[6] Sample message records")
        available = [
            column for column in [
                "conversation_id",
                "message_position",
                "speaker",
                "message",
                "previous_message",
                "next_message"
            ]
            if column in fresh.columns
        ]
        print(fresh[available].head(10).to_string(index=False))
    else:
        print(
            "\nMessage records and identifiers omitted; "
            "use --show-samples to display."
        )

    print("\n[7] Missing values in required columns")
    print(fresh[required].isnull().sum().to_string())

    print("\n" + "=" * 70)
    print("INSPECTION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
