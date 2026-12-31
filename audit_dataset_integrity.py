
import pandas as pd
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent / "Dialogue_Summarization"
DATA_DIR = BASE_DIR / "data"

FILES = {
    "train": DATA_DIR / "train_conversations.csv",
    "validation": DATA_DIR / "validation_conversations.csv",
    "development": DATA_DIR / "development_pool_15114.csv",
    "gold": DATA_DIR / "gold_evaluation_150.csv"
}


def analyze_file(name, path):
    df = pd.read_csv(path)

    df["conversation"] = df["conversation"].fillna("").astype(str)

    print("\n" + "=" * 65)
    print(f"{name.upper()} INTEGRITY AUDIT")
    print("=" * 65)

    print("Total rows:", len(df))

    print("Missing conversation IDs:",
          df["conversation_id"].isna().sum())

    print("Duplicate conversation IDs:",
          df["conversation_id"].duplicated().sum())

    print("Duplicate conversation texts:",
          df["conversation"].duplicated().sum())

    print("Empty conversations:",
          (df["conversation"].str.strip() == "").sum())

    if "num_turns" in df.columns:
        print("\nNUM_TURNS COLUMN")
        print(df["num_turns"].describe().to_string())

    message_counts = df["conversation"].apply(
        lambda text: len(
            re.findall(
                r"(?im)^\s*(?:user|assistant)\s*:",
                text
            )
        )
    )

    print("\nACTUAL SPEAKER MESSAGE COUNTS")
    print(message_counts.describe().to_string())

    print("\nTURN COUNT COMPARISON")

    if "num_turns" in df.columns:
        comparison = pd.DataFrame({
            "stored_num_turns": df["num_turns"],
            "detected_messages": message_counts
        })

        print(comparison.head(10).to_string(index=False))

    df["devanagari"] = df["conversation"].apply(
        lambda x: len(re.findall(r"[\u0900-\u097F]", x))
    )

    df["latin"] = df["conversation"].apply(
        lambda x: len(re.findall(r"[A-Za-z]", x))
    )

    df["script_ratio"] = (
        df["devanagari"] /
        (df["devanagari"] + df["latin"] + 1)
    )

    print("\nSCRIPT RATIO DISTRIBUTION")
    print(df["script_ratio"].describe().to_string())

    return df


def main():
    datasets = {}

    for name, path in FILES.items():
        if not path.exists():
            raise FileNotFoundError(path)

        datasets[name] = analyze_file(name, path)

    print("\n" + "=" * 65)
    print("CROSS-DATASET OVERLAP AUDIT")
    print("=" * 65)

    names = list(datasets.keys())

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            first = names[i]
            second = names[j]

            ids_a = set(datasets[first]["conversation_id"])
            ids_b = set(datasets[second]["conversation_id"])

            text_a = set(datasets[first]["conversation"])
            text_b = set(datasets[second]["conversation"])

            print(f"\n{first} vs {second}")
            print("Overlapping IDs:", len(ids_a & ids_b))
            print("Identical conversations:", len(text_a & text_b))

    print("\n" + "=" * 65)
    print("INTEGRITY AUDIT COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
