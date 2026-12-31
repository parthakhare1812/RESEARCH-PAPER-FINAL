
import argparse
import pandas as pd
import re
from pathlib import Path

def detect_script(text):
    if pd.isna(text) or not str(text).strip():
        return "MISSING"

    text = str(text)

    devanagari = bool(re.search(r"[\u0900-\u097F]", text))
    latin = bool(re.search(r"[A-Za-z]", text))

    if devanagari and latin:
        return "MIXED"

    if devanagari:
        return "DEVANAGARI"

    if latin:
        return "LATIN"

    return "OTHER"


def main():
    parser = argparse.ArgumentParser(
        description="Inspect annotation-language distributions without revealing records."
    )
    parser.add_argument(
        "--show-samples",
        action="store_true",
        help="display sample reference summaries and conversation identifiers",
    )
    args = parser.parse_args()

    path = (
        Path(__file__).resolve().parent
        / "Dialogue_Summarization"
        / "data"
        / "gold_evaluation_150.csv"
    )
    df = pd.read_csv(path)

    for column in ["reference_summary_A", "reference_summary_B"]:
        print("\n" + "=" * 65)
        print(column)
        print("=" * 65)
        counts = df[column].apply(detect_script).value_counts()
        print(counts.to_string())

        if args.show_samples:
            print("\nSample human-written summaries:")
            samples = df[df[column].notna()][
                ["conversation_id", column]
            ].head(5)
            for _, row in samples.iterrows():
                print("\nID:", row["conversation_id"])
                print("Summary:", row[column])

    if not args.show_samples:
        print("\nReference samples and identifiers omitted; use --show-samples to display.")

    print("\nTotal gold conversations:", len(df))
    print("Double annotated:", df["double_annotated"].sum())
    print("\nInspection completed. No files modified.")


if __name__ == "__main__":
    main()
