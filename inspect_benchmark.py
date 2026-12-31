import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description="Inspect generated summaries without displaying private text by default."
    )
    parser.add_argument(
        "--show-content",
        action="store_true",
        help="display the raw dialogue and generated summary",
    )
    args = parser.parse_args()

    path = (
        Path(__file__).resolve().parent
        / "Dialogue_Summarization"
        / "silver_summaries"
        / "local_qwen_benchmark_05.csv"
    )
    df = pd.read_csv(path)

    if not args.show_content:
        print(
            f"Loaded {len(df)} benchmark rows; dialogue and summaries were "
            "not displayed. Use --show-content to reveal them."
        )
        return

    for index, row in df.iterrows():
        print("\n" + "=" * 90)
        print(f"CONVERSATION {index + 1}")
        print("=" * 90)
        print("\nORIGINAL DIALOGUE:\n")
        print(row["conversation"])
        print("\nGENERATED SUMMARY:\n")
        print(row["generated_summary"])
        print("\n" + "-" * 90)
        input("Press Enter to inspect the next conversation...")


if __name__ == "__main__":
    main()
