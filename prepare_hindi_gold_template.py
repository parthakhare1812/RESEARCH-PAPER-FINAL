
import pandas as pd
from pathlib import Path

ROOT = Path("Dialogue_Summarization")

SOURCE = ROOT / "data" / "gold_evaluation_150.csv"
OUTPUT = ROOT / "data" / "gold_hindi_annotation_template.csv"

df = pd.read_csv(SOURCE)

# Preserve all original columns and English references.
df["reference_summary_A_hi"] = ""
df["reference_summary_B_hi"] = ""

df["hindi_annotation_status"] = "PENDING"

df["hindi_annotation_notes"] = ""

# Keep the original annotation assignments.
df.loc[
    df["double_annotated"] == True,
    "hindi_annotation_status"
] = "PENDING_DOUBLE"

df.to_csv(
    OUTPUT,
    index=False,
    encoding="utf-8-sig"
)

print("Hindi gold annotation template created.")
print("Total conversations:", len(df))
print(
    "Double annotated:",
    (df["double_annotated"] == True).sum()
)
print(
    "Single annotated:",
    (df["double_annotated"] == False).sum()
)
print("Total expected Hindi references:",
      df["double_annotated"].sum() * 2
      + (df["double_annotated"] == False).sum())
print("Output:", OUTPUT)
