from pathlib import Path
import pandas as pd
import hashlib

path = (
    Path(__file__).resolve().parent
    / "Dialogue_Summarization"
    / "analysis"
    / "stage89_controlled_integration"
    / "stage89_review_master_300_AI_ASSISTED_NOT_HUMAN_GOLD.csv"
)

if not path.exists():
    raise FileNotFoundError(path)

df = pd.read_csv(path)

print("FILE:", path.name)
print("ROWS:", len(df))
print("COLUMNS:", list(df.columns))
print("MISSING VALUES:")
print(df.isnull().sum())
print("\nLABEL DISTRIBUTION:")
print(df["function_label"].value_counts(dropna=False))

print("\nUNIQUE CONVERSATIONS:", df["conversation_id"].nunique())
print("DUPLICATE ITEM IDs:", df["item_id"].duplicated().sum())

sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
print("\nSHA256:", sha256)

required = {
    "item_id",
    "conversation_id",
    "previous_context",
    "target_message",
    "next_context",
    "function_label"
}

assert required.issubset(df.columns)
assert len(df) == 300
assert df["conversation_id"].nunique() == 300
assert df["function_label"].notna().all()

print("\nDATASET VERIFICATION PASSED")