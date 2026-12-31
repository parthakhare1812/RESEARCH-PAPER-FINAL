
import pandas as pd
from pathlib import Path

ROOT = Path("Dialogue_Summarization")
SOURCE = ROOT / "data" / "gold_evaluation_150.csv"
OUTPUT_DIR = ROOT / "data" / "hindi_annotations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SOURCE)

required_columns = [
    "conversation_id",
    "conversation",
    "num_turns",
    "language",
    "reference_summary_A",
    "reference_summary_B",
    "double_annotated"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")

# Recover the original annotator assignments.
annotator_A = df[df["reference_summary_A"].notna()].copy()
annotator_B = df[df["reference_summary_B"].notna()].copy()

def prepare_assignment(data, annotator):
    result = data[
        ["conversation_id", "conversation", "num_turns", "language"]
    ].copy()

    result["annotator"] = annotator
    result["hindi_summary"] = ""
    result["annotation_status"] = "PENDING"
    result["annotation_notes"] = ""

    return result

file_A = prepare_assignment(annotator_A, "A")
file_B = prepare_assignment(annotator_B, "B")

path_A = OUTPUT_DIR / "hindi_annotator_A.csv"
path_B = OUTPUT_DIR / "hindi_annotator_B.csv"

file_A.to_csv(path_A, index=False, encoding="utf-8-sig")
file_B.to_csv(path_B, index=False, encoding="utf-8-sig")

double_ids = set(
    df.loc[df["double_annotated"] == True, "conversation_id"]
)

overlap = (
    set(file_A["conversation_id"])
    & set(file_B["conversation_id"])
)

print("HINDI ANNOTATION ASSIGNMENTS")
print("Annotator A:", len(file_A))
print("Annotator B:", len(file_B))
print("Double-annotated overlap:", len(overlap))
print("Expected double annotations:", len(double_ids))
print("Assignment overlap correct:", overlap == double_ids)

print("\nFiles created:")
print(path_A)
print(path_B)
