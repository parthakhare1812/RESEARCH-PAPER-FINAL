
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
ANALYSIS_DIR = BASE_DIR / "Dialogue_Summarization" / "analysis"

INPUT_FILE = (
    ANALYSIS_DIR /
    "message_information_features_v5_5_6_pilot.csv"
)

OUTPUT_CSV = (
    ANALYSIS_DIR /
    "message_information_features_v5_5_7_pilot.csv"
)

OUTPUT_JSON = (
    ANALYSIS_DIR /
    "message_information_analysis_v5_5_7_pilot.json"
)


def normalize(text):

    if pd.isna(text):
        return ""

    text = unicodedata.normalize("NFC", str(text))
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)

    return text


# --------------------------------------------------
# EXPLICIT ADVICE PATTERNS
# --------------------------------------------------

ADVICE_PATTERNS = [

    r"तुझे\s+अपने\s+दिल\s+की\s+सुननी\s+चाहिए",

    r"तुम्हें\s+.*\s+करना\s+चाहिए",

    r"तुझे\s+.*\s+करना\s+चाहिए",

    r"तुम\s+.*\s+कर\s+सकते\s+हो",

    r"तू\s+.*\s+कर\s+सकता\s+है",

    r"जो\s+तुझे\s+सही\s+लगे",

    r"जो\s+तुम्हें\s+सही\s+लगे",

    r"मेरी\s+सलाह\s+है",

    r"मैं\s+सुझाव\s+दूंगा",

    r"मैं\s+सुझाव\s+दूंगी",

    r"i\s+suggest",

    r"you\s+should",

    r"you\s+must",

    r"i\s+recommend",

    r"my\s+advice"
]


# --------------------------------------------------
# NON-PROPOSAL PATTERNS
# --------------------------------------------------

NON_PROPOSAL_PATTERNS = [

    r"तू\s+बहुत\s+अच्छा\s+है",

    r"तुम\s+बहुत\s+अच्छे\s+हो",

    r"बहुत\s+अच्छा\s+यार",

    r"वाह\s+यार",

    r"तू\s+तो\s+philosopher\s+हो\s+गया",

    r"मुझे\s+लगता\s+है\s+कि"
]


def contains_pattern(text, patterns):

    return any(
        re.search(pattern, text, re.IGNORECASE)
        for pattern in patterns
    )


def classify_v5_5_7(row):

    message = normalize(row["message"])

    old_function = str(
        row["proposal_function_v5_5_6"]
    )

    old_indicator = int(
        row["proposal_indicator_v5_5_6"]
    )

    function = old_function
    indicator = old_indicator

    reason = "retained_v5_5_6_classification"

    ambiguous = bool(
        row["proposal_ambiguous_v5_5_6"]
    )

    # Explicit advice and actionable recommendations
    if contains_pattern(message, ADVICE_PATTERNS):

        function = "Proposal"
        indicator = 1

        reason = (
            "explicit_advice_or_actionable_recommendation"
        )

        ambiguous = False

    # Preserve ordinary compliments and non-actionable opinions
    elif contains_pattern(
        message,
        NON_PROPOSAL_PATTERNS
    ):

        function = "Other"
        indicator = 0

        reason = (
            "non_actionable_opinion_or_compliment"
        )

        ambiguous = False

    return pd.Series({

        "proposal_function_v5_5_7": function,

        "proposal_indicator_v5_5_7": indicator,

        "proposal_decision_reason_v5_5_7": reason,

        "proposal_ambiguous_v5_5_7": ambiguous,

        "proposal_prediction_changed_vs_v5_5_6": (
            indicator != old_indicator
        )
    })


def main():

    print("=" * 65)
    print("V5.5.7 ADVICE AND RECOMMENDATION DETECTION - PILOT")
    print("=" * 65)

    # --------------------------------------------------
    # STEP 1: LOAD V5.5.6
    # --------------------------------------------------

    print("\n[1/6] Loading V5.5.6 pilot dataset...")

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    if len(df) != 100:

        raise ValueError(
            f"Expected 100 examples, found {len(df)}"
        )

    print(f"Validation examples: {len(df)}")

    # --------------------------------------------------
    # STEP 2: VALIDATE INPUT
    # --------------------------------------------------

    print("\n[2/6] Validating input columns...")

    required_columns = [

        "validation_id",
        "message",
        "proposal_function_v5_5_6",
        "proposal_indicator_v5_5_6",
        "proposal_ambiguous_v5_5_6"
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing columns: {missing}"
        )

    if df["validation_id"].nunique() != 100:

        raise ValueError(
            "Duplicate validation IDs detected."
        )

    print("Input validation successful.")

    # --------------------------------------------------
    # STEP 3: APPLY CLASSIFICATION
    # --------------------------------------------------

    print("\n[3/6] Applying V5.5.7 classification rules...")

    results = df.apply(
        classify_v5_5_7,
        axis=1
    )

    df = pd.concat(
        [df, results],
        axis=1
    )

    # --------------------------------------------------
    # STEP 4: VALIDATE OUTPUT
    # --------------------------------------------------

    print("\n[4/6] Validating predictions...")

    if not df[
        "proposal_indicator_v5_5_7"
    ].isin([0, 1]).all():

        raise ValueError(
            "Invalid binary predictions."
        )

    changed = int(
        df[
            "proposal_prediction_changed_vs_v5_5_6"
        ].sum()
    )

    print("All 100 predictions validated.")

    # --------------------------------------------------
    # STEP 5: SAVE OUTPUTS
    # --------------------------------------------------

    print("\n[5/6] Saving V5.5.7 outputs...")

    df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    function_distribution = (
        df["proposal_function_v5_5_7"]
        .value_counts()
        .to_dict()
    )

    binary_distribution = (
        df["proposal_indicator_v5_5_7"]
        .value_counts()
        .to_dict()
    )

    changed_examples = df.loc[
        df["proposal_prediction_changed_vs_v5_5_6"],
        [
            "validation_id",
            "message",
            "proposal_function_v5_5_6",
            "proposal_indicator_v5_5_6",
            "proposal_function_v5_5_7",
            "proposal_indicator_v5_5_7",
            "proposal_decision_reason_v5_5_7"
        ]
    ]

    report = {

        "version": "V5.5.7",

        "status": "experimental_pilot",

        "total_examples": len(df),

        "unique_validation_ids": int(
            df["validation_id"].nunique()
        ),

        "function_distribution": {
            str(k): int(v)
            for k, v in function_distribution.items()
        },

        "binary_proposal_distribution": {
            str(k): int(v)
            for k, v in binary_distribution.items()
        },

        "changed_predictions_vs_v5_5_6": changed,

        "changed_validation_ids": (
            changed_examples["validation_id"].tolist()
        ),

        "ambiguous_examples": int(
            df["proposal_ambiguous_v5_5_7"].sum()
        ),

        "independently_human_validated": False
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=4,
            ensure_ascii=False
        )

    # --------------------------------------------------
    # STEP 6: DISPLAY RESULTS
    # --------------------------------------------------

    print("\n[6/6] V5.5.7 PILOT COMPLETED")

    print("\nFUNCTION DISTRIBUTION:")

    print(
        df["proposal_function_v5_5_7"].value_counts()
    )

    print("\nBINARY PROPOSAL DISTRIBUTION:")

    print(
        df["proposal_indicator_v5_5_7"].value_counts()
    )

    print(
        "\nCHANGED PREDICTIONS VS V5.5.6:",
        changed
    )

    print("\nCHANGED EXAMPLES:")

    if len(changed_examples):

        print(
            changed_examples.to_string(index=False)
        )

    else:

        print("No predictions changed.")

    print("\nOUTPUT FILES:")
    print(OUTPUT_CSV)
    print(OUTPUT_JSON)

    print("\nPrevious version files remain unchanged.")

    print(
        "\nNOTE: Experimental pilot; independent human validation is pending."
    )


if __name__ == "__main__":
    main()
