
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
ANALYSIS_DIR = BASE_DIR / "Dialogue_Summarization" / "analysis"

INPUT_FILE = ANALYSIS_DIR / "message_information_features_v5_5_5_pilot.csv"

OUTPUT_CSV = ANALYSIS_DIR / "message_information_features_v5_5_6_pilot.csv"
OUTPUT_JSON = ANALYSIS_DIR / "message_information_analysis_v5_5_6_pilot.json"


def normalize(text):
    if pd.isna(text):
        return ""
    text = unicodedata.normalize("NFC", str(text))
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def contains_pattern(text, patterns):
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


ACCEPTANCE_PATTERNS = [
    r"तुम्हारी बात सही है",
    r"मैं भी देखना चाहता हूँ",
    r"मैं भी देखना चाहता हूं",
    r"बेस्ट आइडिया है",
]

EXPLICIT_WAIT_ACTION_PATTERNS = [
    r"इंतजार\s*कर",
    r"इंतज़ार\s*कर",
    r"थोड़ा\s*और\s*इंतजार",
    r"थोड़ा\s*और\s*इंतज़ार",
]

VAGUE_ACTION_PATTERNS = [
    r"कुछ करना पड़ेगा",
    r"कुछ करना होगा",
    r"कुछ तो करना पड़ेगा",
    r"कुछ तो करना होगा",
]


def classify_v5_5_6(row):
    message = normalize(row["message"])
    previous = normalize(row["previous_message"])
    next_message = normalize(row["next_message"])

    old_function = str(row["proposal_function_v5_5_5"])
    old_indicator = int(row["proposal_indicator_v5_5_5"])

    function = old_function
    indicator = old_indicator
    reason = "retained_v5_5_5_classification"
    ambiguous = bool(row["proposal_ambiguous_v5_5_5"])

    # Rule 1: Acceptance must not become a new proposal
    if contains_pattern(message, ACCEPTANCE_PATTERNS):
        function = "Acceptance"
        indicator = 0
        reason = "contextual_acceptance_of_existing_suggestion"
        ambiguous = False

    # Rule 2: Specific advice to wait is an identifiable action
    elif contains_pattern(message, EXPLICIT_WAIT_ACTION_PATTERNS):
        function = "Proposal"
        indicator = 1
        reason = "explicit_advice_recommending_waiting"
        ambiguous = False

    # Rule 3: A vague need for action is not a specific proposal
    elif contains_pattern(message, VAGUE_ACTION_PATTERNS):
        function = "Other"
        indicator = 0
        reason = "unspecified_action_without_concrete_recommendation"
        ambiguous = False

    return pd.Series({
        "proposal_function_v5_5_6": function,
        "proposal_indicator_v5_5_6": indicator,
        "proposal_decision_reason_v5_5_6": reason,
        "proposal_ambiguous_v5_5_6": ambiguous,
        "proposal_prediction_changed_vs_v5_5_5": (
            indicator != old_indicator
        )
    })


def main():
    print("=" * 65)
    print("V5.5.6 CONTEXT-AWARE PROPOSAL DETECTION - PILOT")
    print("=" * 65)

    print("\n[1/5] Loading V5.5.5 pilot...")
    df = pd.read_csv(INPUT_FILE)

    if len(df) != 100:
        raise ValueError(
            f"Expected 100 validation examples, found {len(df)}"
        )

    required_columns = [
        "validation_id",
        "message",
        "previous_message",
        "next_message",
        "proposal_function_v5_5_5",
        "proposal_indicator_v5_5_5",
        "proposal_ambiguous_v5_5_5"
    ]

    missing = [c for c in required_columns if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    print(f"Validation examples: {len(df)}")

    print("\n[2/5] Applying V5.5.6 classification rules...")
    results = df.apply(classify_v5_5_6, axis=1)
    df = pd.concat([df, results], axis=1)

    print("\n[3/5] Validating output...")
    if df["validation_id"].nunique() != 100:
        raise ValueError("Duplicate or missing validation IDs detected.")

    if not df["proposal_indicator_v5_5_6"].isin([0, 1]).all():
        raise ValueError("Invalid binary proposal indicators detected.")

    print("All 100 examples validated.")

    print("\n[4/5] Saving separate V5.5.6 outputs...")
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    function_counts = (
        df["proposal_function_v5_5_6"]
        .value_counts()
        .to_dict()
    )

    binary_counts = (
        df["proposal_indicator_v5_5_6"]
        .value_counts()
        .to_dict()
    )

    changed = int(
        df["proposal_prediction_changed_vs_v5_5_5"].sum()
    )

    report = {
        "version": "V5.5.6",
        "status": "experimental_pilot",
        "total_examples": len(df),
        "unique_validation_ids": int(
            df["validation_id"].nunique()
        ),
        "function_distribution": {
            str(k): int(v)
            for k, v in function_counts.items()
        },
        "binary_proposal_distribution": {
            str(k): int(v)
            for k, v in binary_counts.items()
        },
        "changed_predictions_vs_v5_5_5": changed,
        "ambiguous_examples": int(
            df["proposal_ambiguous_v5_5_6"].sum()
        ),
        "independently_human_validated": False
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, ensure_ascii=False)

    print("\n[5/5] V5.5.6 PILOT COMPLETED")
    print("\nFUNCTION DISTRIBUTION:")
    print(df["proposal_function_v5_5_6"].value_counts())

    print("\nBINARY PROPOSAL DISTRIBUTION:")
    print(df["proposal_indicator_v5_5_6"].value_counts())

    print(
        "\nCHANGED PREDICTIONS VS V5.5.5:",
        changed
    )

    print(
        "\nAMBIGUOUS EXAMPLES:",
        report["ambiguous_examples"]
    )

    print("\nOUTPUT FILES:")
    print(OUTPUT_CSV)
    print(OUTPUT_JSON)

    print("\nPrevious version files remain unchanged.")
    print("Experimental pilot; independent human validation is pending.")


if __name__ == "__main__":
    main()
