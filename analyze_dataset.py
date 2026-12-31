
import argparse
import pandas as pd
import re
import json
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent / "Dialogue_Summarization"
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "analysis"

FILES = {
    "train": DATA_DIR / "train_conversations.csv",
    "validation": DATA_DIR / "validation_conversations.csv",
    "development": DATA_DIR / "development_pool_15114.csv",
    "gold": DATA_DIR / "gold_evaluation_150.csv"
}


def count_scripts(text):
    text = str(text)

    devanagari = len(re.findall(r"[\u0900-\u097F]", text))
    latin = len(re.findall(r"[A-Za-z]", text))

    return devanagari, latin


def analyze_dataset(name, path, show_sample=False):
    print(f"\n{'=' * 65}")
    print(f"ANALYZING {name.upper()} DATASET")
    print("=" * 65)

    if not path.exists():
        print("FILE NOT FOUND:", path)
        return None

    df = pd.read_csv(path)

    print("Rows:", len(df))
    print("Columns:", list(df.columns))

    if "conversation" not in df.columns:
        print("No conversation column found.")
        return None

    df["conversation"] = df["conversation"].fillna("").astype(str)

    df["character_count"] = df["conversation"].str.len()
    df["word_count"] = df["conversation"].str.split().str.len()

    df["turn_count"] = df["conversation"].apply(
        lambda x: len(
            re.findall(r"(?im)^\s*(?:user|assistant|speaker\s*\d+)\s*:", x)
        )
    )

    df["devanagari_count"] = df["conversation"].apply(
        lambda x: count_scripts(x)[0]
    )

    df["latin_count"] = df["conversation"].apply(
        lambda x: count_scripts(x)[1]
    )

    df["devanagari_ratio"] = (
        df["devanagari_count"] /
        (df["devanagari_count"] + df["latin_count"] + 1)
    )

    print("\nCONVERSATION STATISTICS")

    print("Average characters:", round(df["character_count"].mean(), 2))
    print("Median characters:", round(df["character_count"].median(), 2))
    print("Average words:", round(df["word_count"].mean(), 2))
    print("Median words:", round(df["word_count"].median(), 2))
    print("Average detected turns:", round(df["turn_count"].mean(), 2))

    print("\nSCRIPT STATISTICS")

    print(
        "Average Devanagari characters:",
        round(df["devanagari_count"].mean(), 2)
    )

    print(
        "Average Latin characters:",
        round(df["latin_count"].mean(), 2)
    )

    print(
        "Average Devanagari ratio:",
        round(df["devanagari_ratio"].mean(), 4)
    )

    print("\nLANGUAGE DISTRIBUTION")

    if "language" in df.columns:
        print(df["language"].value_counts(dropna=False).to_string())

    print("\nCONVERSATION LENGTH DISTRIBUTION")

    print(
        pd.cut(
            df["word_count"],
            bins=[-1, 50, 100, 200, 400, 800, float("inf")],
            labels=[
                "0-50",
                "51-100",
                "101-200",
                "201-400",
                "401-800",
                "800+"
            ]
        ).value_counts(sort=False).to_string()
    )

    if show_sample:
        print("\nSAMPLE CONVERSATION")
        print(df.iloc[0]["conversation"][:1500])
    else:
        print("\nConversation sample omitted; use --show-sample to display it.")

    return {
        "dataset": name,
        "rows": len(df),
        "average_words": round(df["word_count"].mean(), 2),
        "median_words": round(df["word_count"].median(), 2),
        "average_characters": round(df["character_count"].mean(), 2),
        "average_turns_detected": round(df["turn_count"].mean(), 2),
        "average_devanagari_ratio": round(
            df["devanagari_ratio"].mean(), 4
        ),
        "language_distribution": (
            df["language"].value_counts(dropna=False).to_dict()
            if "language" in df.columns else {}
        )
    }


def main():
    parser = argparse.ArgumentParser(
        description="Summarize dataset structure without displaying dialogue by default."
    )
    parser.add_argument(
        "--show-sample",
        action="store_true",
        help="display up to 1,500 characters from the first dialogue",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summaries = []

    print("HINGLISH DATASET ANALYSIS")
    print("Project:", BASE_DIR)

    for name, path in FILES.items():
        result = analyze_dataset(name, path, show_sample=args.show_sample)

        if result:
            summaries.append(result)

    output_file = OUTPUT_DIR / "dataset_analysis_summary.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(
            summaries,
            file,
            indent=4,
            ensure_ascii=False,
            default=str
        )

    print("\n" + "=" * 65)
    print("DATASET ANALYSIS COMPLETED")
    print("=" * 65)
    print("Report saved to:", output_file)


if __name__ == "__main__":
    main()
