
import pandas as pd
import re
from pathlib import Path

ROOT = Path("Dialogue_Summarization/data/hindi_annotations")

FILES = [
    ROOT / "hindi_annotator_A.csv",
    ROOT / "hindi_annotator_B.csv"
]

DEVANAGARI_PATTERN = re.compile(r"[\u0900-\u097F]")
LATIN_PATTERN = re.compile(r"[A-Za-z]")

for file in FILES:
    print("\n" + "=" * 65)
    print("FILE:", file.name)
    print("=" * 65)

    df = pd.read_csv(file)

    missing = df["hindi_summary"].isna().sum()

    empty = (
        df["hindi_summary"]
        .fillna("")
        .astype(str)
        .str.strip()
        .eq("")
        .sum()
    )

    completed = df[
        df["hindi_summary"].notna()
        & df["hindi_summary"].astype(str).str.strip().ne("")
    ]

    devanagari = completed["hindi_summary"].astype(str).apply(
        lambda x: bool(DEVANAGARI_PATTERN.search(x))
    )

    latin = completed["hindi_summary"].astype(str).apply(
        lambda x: bool(LATIN_PATTERN.search(x))
    )

    print("Total assignments:", len(df))
    print("Completed summaries:", len(completed))
    print("Missing summaries:", missing)
    print("Empty summaries:", empty)
    print("Summaries containing Devanagari:", devanagari.sum())
    print("Summaries containing Latin characters:", latin.sum())
    print("Pending annotations:", len(df) - len(completed))

    if len(completed):
        print(
            "Average word count:",
            round(
                completed["hindi_summary"]
                .astype(str)
                .apply(lambda x: len(x.split()))
                .mean(),
                2
            )
        )

    print("\nAnnotation status:")
    print(df["annotation_status"].value_counts(dropna=False))

print("\nValidation inspection completed.")
print("No annotation files were modified.")
