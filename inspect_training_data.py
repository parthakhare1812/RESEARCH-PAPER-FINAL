
import argparse
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent / "Dialogue_Summarization"

FILES = {
    "Training": BASE_DIR / "data" / "train_conversations.csv",
    "Validation": BASE_DIR / "data" / "validation_conversations.csv",
    "Development": BASE_DIR / "data" / "development_pool_15114.csv",
    "Gold Evaluation": BASE_DIR / "data" / "gold_evaluation_150.csv",
}


def main():
    parser = argparse.ArgumentParser(
        description="Inspect dataset structure without displaying dialogue by default."
    )
    parser.add_argument(
        "--show-sample",
        action="store_true",
        help="display up to 500 characters from the first training conversation",
    )
    args = parser.parse_args()

    for name, path in FILES.items():
        print("\n" + "=" * 65)
        print(name.upper())
        print("=" * 65)

        if not path.exists():
            print("FILE NOT FOUND:", path)
            continue

        df = pd.read_csv(path)

        print("Rows:", len(df))
        print("Columns:", list(df.columns))

        summary_columns = [
            col for col in df.columns
            if "summary" in col.lower()
            or "target" in col.lower()
            or "reference" in col.lower()
        ]

        print("Potential summary columns:", summary_columns)

        if "conversation" in df.columns:
            if args.show_sample:
                print("\nSample conversation:")
                print(str(df.iloc[0]["conversation"])[:500])
            else:
                print("\nConversation sample omitted; use --show-sample to display it.")

        for col in summary_columns:
            non_empty = df[col].notna().sum()
            print(f"{col}: {non_empty} non-empty values")


if __name__ == "__main__":
    main()
