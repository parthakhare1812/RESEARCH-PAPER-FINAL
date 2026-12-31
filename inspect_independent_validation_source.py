
import argparse
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent / "Dialogue_Summarization"
DATA_FILE = BASE_DIR / "data" / "train_conversations.csv"
REFERENCE_FILE = (
    BASE_DIR / "analysis" /
    "v5_5_7_human_reference_evaluation_100.csv"
)

def main():
    parser = argparse.ArgumentParser(
        description="Inspect validation-source statistics without displaying rows."
    )
    parser.add_argument(
        "--show-samples",
        action="store_true",
        help="display source rows, conversation identifiers, and dialogue context",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("INDEPENDENT VALIDATION SOURCE INSPECTION")
    print("=" * 70)
    data = pd.read_csv(DATA_FILE)
    reference = pd.read_csv(REFERENCE_FILE)

    print("\n[1] ORIGINAL DATASET")
    print("Rows:", len(data))
    print("Columns:", list(data.columns))
    print("\nData types:")
    print(data.dtypes.to_string())

    print("\n[2] MISSING VALUES")
    print(data.isnull().sum().to_string())

    print("\n[3] CONVERSATION STRUCTURE")

    if "conversation_id" in data.columns:
        print("Unique conversations:", data["conversation_id"].nunique())
        print("Duplicate conversation IDs:",
              data["conversation_id"].duplicated().sum())

    if "conversation_id" in data.columns and "message_position" in data.columns:
        print("Duplicate conversation-position pairs:",
              data.duplicated(
                  subset=["conversation_id", "message_position"]
              ).sum())

    print("\n[4] PREVIOUS PILOT REFERENCE")

    print("Reference rows:", len(reference))

    if "conversation_id" in reference.columns:
        old_ids = set(reference["conversation_id"].dropna().astype(str))
        print("Unique conversations in previous pilot:", len(old_ids))
    else:
        old_ids = set()
        print("WARNING: conversation_id missing from reference file.")

    if args.show_samples:
        print("\n[5] SAMPLE DATA")
        print(data.head(5).to_string(index=False))
    else:
        print("\nSource rows and identifiers omitted; use --show-samples to display.")

    print("\n[6] PREVIOUS PILOT COLUMNS")
    print(reference.columns.tolist())

    print("\n" + "=" * 70)
    print("INSPECTION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
