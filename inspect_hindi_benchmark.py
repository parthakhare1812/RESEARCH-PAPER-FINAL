
import argparse
import pandas as pd
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(
        description="Inspect generated summaries without displaying private text by default."
    )
    parser.add_argument(
        "--show-content",
        action="store_true",
        help="display raw dialogue, generated summaries, and row identifiers",
    )
    args = parser.parse_args()

    path = (
        Path(__file__).resolve().parent
        / "Dialogue_Summarization"
        / "silver_summaries"
        / "local_qwen_hindi_benchmark_05.csv"
    )
    df = pd.read_csv(path)

    if not args.show_content:
        print(
            f"Loaded {len(df)} benchmark rows; dialogue, summaries, and "
            "identifiers were not displayed. Use --show-content to reveal them."
        )
        return

    for i, row in df.iterrows():
        print("\n" + "=" * 90)
        print(f"CONVERSATION {i + 1}")
        print("=" * 90)
        print("\nORIGINAL HINGLISH DIALOGUE:\n")
        print(row["conversation"])
        print("\nQWEN HINDI SUMMARY:\n")
        print(row["generated_summary"])
        print("\nGENERATION DETAILS:")
        print("ID:", row["conversation_id"])
        print("Time:", row["generation_time_seconds"])
        print("Output tokens:", row["output_tokens"])
        print("Word count:", row["word_count"])
        input("\nPress Enter for next conversation...")

    print("\nInspection completed.")


if __name__ == "__main__":
    main()
