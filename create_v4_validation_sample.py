
import pandas as pd
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent

PROJECT_DIR = (
    CURRENT_DIR
    if (CURRENT_DIR / "data").exists()
    else CURRENT_DIR / "Dialogue_Summarization"
)

INPUT_FILE = (
    PROJECT_DIR / "analysis" /
    "message_information_features_v4.csv"
)

OUTPUT_DIR = PROJECT_DIR / "analysis"

df = pd.read_csv(INPUT_FILE)

features = [
    "question",
    "negation_indicator",
    "proposal_indicator",
    "tentative_future_indicator",
    "definite_future_indicator",
    "explicit_promise_indicator",
    "weekday_reference",
    "relative_day_reference",
    "numeric_date_reference",
    "clock_time_reference",
    "time_of_day_reference",
    "quantity_reference",
    "numeric_range_reference"
]

samples = []

for feature in features:

    detected = df[df[feature] == 1]
    not_detected = df[df[feature] == 0]

    positive_sample = detected.sample(
        n=min(5, len(detected)),
        random_state=42
    ).copy()

    negative_sample = not_detected.sample(
        n=min(5, len(not_detected)),
        random_state=42
    ).copy()

    for sample, group in [
        (positive_sample, "detected"),
        (negative_sample, "not_detected")
    ]:

        if sample.empty:
            continue

        sample["validation_feature"] = feature
        sample["automatic_detection"] = (
            1 if group == "detected" else 0
        )

        samples.append(sample)

result = pd.concat(samples, ignore_index=True)

result = result[
    [
        "conversation_id",
        "message_position",
        "speaker",
        "message",
        "validation_feature",
        "automatic_detection"
    ]
]

result["manual_label"] = ""
result["review_notes"] = ""

output_file = (
    OUTPUT_DIR /
    "v4_manual_validation_template.csv"
)

result.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

print("\nV4 MANUAL VALIDATION SAMPLE")
print("Total validation rows:", len(result))

print("\nFeature-wise sample counts:")
print(
    result.groupby(
        ["validation_feature", "automatic_detection"]
    ).size().to_string()
)

print("\nSaved to:")
print(output_file)
