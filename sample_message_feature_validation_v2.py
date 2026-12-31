
import pandas as pd
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent

PROJECT_DIR = (
    CURRENT_DIR
    if (CURRENT_DIR / "data").exists()
    else CURRENT_DIR / "Dialogue_Summarization"
)

INPUT_FILE = (
    PROJECT_DIR
    / "analysis"
    / "message_information_features_v2.csv"
)

OUTPUT_DIR = PROJECT_DIR / "analysis"

df = pd.read_csv(INPUT_FILE)

features = [
    "question",
    "explicit_negation",
    "suggestion_proposal",
    "future_intention",
    "confirmed_commitment",
    "explicit_date",
    "relative_day",
    "clock_time",
    "time_of_day",
    "quantity"
]

samples = []

for feature in features:

    matching = df[df[feature] == 1]

    if matching.empty:
        print(f"Skipping {feature}: no matches")
        continue

    selected = matching.sample(
        n=min(10, len(matching)),
        random_state=42
    ).copy()

    selected["sampled_feature"] = feature

    samples.append(selected)

if not samples:
    raise ValueError("No matching feature examples found.")

result = pd.concat(samples, ignore_index=True)

result = result[
    [
        "conversation_id",
        "message_position",
        "speaker",
        "message",
        "sampled_feature"
    ]
]

output_file = (
    OUTPUT_DIR
    / "message_feature_validation_sample_v2.csv"
)

result.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

print("\nV2 FEATURE VALIDATION SAMPLE")
print("Total examples:", len(result))

print("\nSamples per feature:")
print(result["sampled_feature"].value_counts())

print("\nSaved to:")
print(output_file)
