
import json
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
ANALYSIS_DIR = BASE_DIR / "Dialogue_Summarization" / "analysis"

INPUT_FILE = (
    ANALYSIS_DIR /
    "v5_5_human_reference_evaluation_100.csv"
)

OUTPUT_CSV = (
    ANALYSIS_DIR /
    "v5_5_6_error_analysis_100.csv"
)

OUTPUT_JSON = (
    ANALYSIS_DIR /
    "v5_5_6_error_analysis_report.json"
)


MODEL_COLUMNS = {
    "V5.3": "proposal_indicator_v5_3",
    "V5.5.4": "proposal_indicator_v5_5_4",
    "V5.5.5": "proposal_indicator_v5_5_5",
    "V5.5.6": "proposal_indicator_v5_5_6"
}


def main():

    print("=" * 70)
    print("V5.5.6 ERROR ANALYSIS")
    print("=" * 70)

    # --------------------------------------------------
    # STEP 1: LOAD DATA
    # --------------------------------------------------

    print("\n[1/7] Loading human reference evaluation dataset...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    if len(df) != 100:
        raise ValueError(
            f"Expected 100 examples, found {len(df)}"
        )

    print(f"Loaded {len(df)} examples.")

    # --------------------------------------------------
    # STEP 2: VALIDATE COLUMNS
    # --------------------------------------------------

    print("\n[2/7] Validating required columns...")

    required_columns = [
        "validation_id",
        "message",
        "previous_message",
        "next_message",
        "full_conversation",
        "human_proposal_label",
        "human_proposal_function"
    ] + list(MODEL_COLUMNS.values())

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    print("All required columns available.")

    # --------------------------------------------------
    # STEP 3: IDENTIFY ERRORS
    # --------------------------------------------------

    print("\n[3/7] Identifying model errors...")

    actual = df["human_proposal_label"].astype(int)

    for version, column in MODEL_COLUMNS.items():

        df[f"{version}_error"] = (
            df[column].astype(int) != actual
        )

        df[f"{version}_error_type"] = "Correct"

        df.loc[
            (actual == 1) & (df[column] == 0),
            f"{version}_error_type"
        ] = "False Negative"

        df.loc[
            (actual == 0) & (df[column] == 1),
            f"{version}_error_type"
        ] = "False Positive"

    # --------------------------------------------------
    # STEP 4: EXTRACT V5.5.6 ERRORS
    # --------------------------------------------------

    print("\n[4/7] Extracting V5.5.6 errors...")

    v56_errors = df[
        df["V5.5.6_error"]
    ].copy()

    false_negatives = v56_errors[
        v56_errors["V5.5.6_error_type"] == "False Negative"
    ].copy()

    false_positives = v56_errors[
        v56_errors["V5.5.6_error_type"] == "False Positive"
    ].copy()

    print(f"Total V5.5.6 errors: {len(v56_errors)}")
    print(f"False negatives: {len(false_negatives)}")
    print(f"False positives: {len(false_positives)}")

    # --------------------------------------------------
    # STEP 5: CROSS-VERSION ERROR COMPARISON
    # --------------------------------------------------

    print("\n[5/7] Comparing errors across versions...")

    error_summary = {}

    for version in MODEL_COLUMNS:

        column = f"{version}_error_type"

        counts = df[column].value_counts().to_dict()

        error_summary[version] = {
            "correct": int(counts.get("Correct", 0)),
            "false_positive": int(
                counts.get("False Positive", 0)
            ),
            "false_negative": int(
                counts.get("False Negative", 0)
            ),
            "total_errors": int(
                df[f"{version}_error"].sum()
            )
        }

    # --------------------------------------------------
    # STEP 6: CREATE DETAILED OUTPUT
    # --------------------------------------------------

    print("\n[6/7] Saving error analysis...")

    output_columns = [
        "validation_id",
        "speaker",
        "message",
        "previous_message",
        "next_message",
        "full_conversation",
        "human_proposal_label",
        "human_proposal_function",
        "proposal_function_v5_5_6",
        "proposal_decision_reason_v5_5_6",
        "proposal_ambiguous_v5_5_6"
    ]

    for version, column in MODEL_COLUMNS.items():

        output_columns.extend([
            column,
            f"{version}_error_type"
        ])

    output_df = df[output_columns].copy()

    output_df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------
    # STEP 7: GENERATE REPORT
    # --------------------------------------------------

    report = {
        "analysis": "V5.5.6 Error Analysis",
        "total_examples": len(df),
        "v5_5_6_total_errors": len(v56_errors),
        "v5_5_6_false_negatives": len(false_negatives),
        "v5_5_6_false_positives": len(false_positives),
        "cross_version_error_summary": error_summary,

        "v5_5_6_false_negative_ids": (
            false_negatives["validation_id"].tolist()
        ),

        "v5_5_6_false_positive_ids": (
            false_positives["validation_id"].tolist()
        ),

        "error_analysis_note": (
            "Errors are measured against the current "
            "user-approved 100-example reference set. "
            "Independent annotation validation is pending."
        )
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

    print("\n" + "=" * 70)
    print("V5.5.6 ERROR ANALYSIS COMPLETED")
    print("=" * 70)

    print("\nCROSS-VERSION ERROR SUMMARY:")

    for version, metrics in error_summary.items():

        print(f"\n{version}")

        for key, value in metrics.items():

            print(f"{key}: {value}")

    print("\nV5.5.6 FALSE NEGATIVES:")

    if len(false_negatives) > 0:

        print(
            false_negatives[
                ["validation_id", "message"]
            ].to_string(index=False)
        )

    else:
        print("None")

    print("\nV5.5.6 FALSE POSITIVES:")

    if len(false_positives) > 0:

        print(
            false_positives[
                ["validation_id", "message"]
            ].to_string(index=False)
        )

    else:
        print("None")

    print("\nOUTPUT FILES:")
    print(OUTPUT_CSV)
    print(OUTPUT_JSON)

    print(
        "\nNo model prediction files have been modified."
    )


if __name__ == "__main__":
    main()
