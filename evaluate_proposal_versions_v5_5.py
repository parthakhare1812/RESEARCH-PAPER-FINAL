
import json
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
    "v5_5_human_reference_evaluation_100.csv"
)

OUTPUT_JSON = (
    ANALYSIS_DIR /
    "v5_5_model_comparison_report.json"
)


FUNCTION_GROUPS = {
    "Proposal": [
        "P002", "P004", "P005", "P006", "P007", "P009",
        "P011", "P012", "P014", "P015", "P020", "P023",
        "P024", "P026", "P027", "P029", "P037", "P039",
        "P040", "P041", "P042", "P043", "P045", "P048",
        "P050", "P052", "P057", "P072", "P074", "P078",
        "P079", "P085", "P087", "P088", "P095", "P096",
        "P098"
    ],

    "Acceptance": [
        "P010", "P019", "P046", "P059",
        "P064", "P067", "P083"
    ],

    "Commitment": [
        "P031", "P032", "P034", "P035",
        "P036", "P054", "P069"
    ],

    "Conversational Transition": [
        "P016", "P051", "P055"
    ]
}


def calculate_metrics(actual, predicted):

    actual = actual.astype(int)
    predicted = predicted.astype(int)

    tp = int(((actual == 1) & (predicted == 1)).sum())
    tn = int(((actual == 0) & (predicted == 0)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())

    precision = (
        tp / (tp + fp)
        if tp + fp > 0 else 0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0 else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    accuracy = (
        (tp + tn) / len(actual)
        if len(actual) > 0 else 0
    )

    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4)
    }


def main():

    print("=" * 65)
    print("V5.5 PROPOSAL DETECTION - CORRECTED HUMAN REFERENCE EVALUATION")
    print("=" * 65)

    # --------------------------------------------------
    # STEP 1: LOAD DATA
    # --------------------------------------------------

    print("\n[1/7] Loading V5.5.6 pilot dataset...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    if len(df) != 100:
        raise ValueError(
            f"Expected 100 records, found {len(df)}"
        )

    if df["validation_id"].nunique() != 100:
        raise ValueError(
            "Duplicate or missing validation IDs detected."
        )

    print(f"Loaded {len(df)} unique examples.")

    # --------------------------------------------------
    # STEP 2: PREPARE HUMAN ANNOTATIONS
    # --------------------------------------------------

    print("\n[2/7] Preparing corrected human annotations...")

    function_map = {}

    for function, ids in FUNCTION_GROUPS.items():

        for validation_id in ids:

            if validation_id in function_map:
                raise ValueError(
                    f"Duplicate annotation: {validation_id}"
                )

            function_map[validation_id] = function

    all_ids = set(df["validation_id"])

    # Unlisted examples are classified as Other.
    for validation_id in all_ids:

        if validation_id not in function_map:
            function_map[validation_id] = "Other"

    # Explicit correction of P094.
    function_map["P094"] = "Other"

    if set(function_map) != all_ids:
        raise ValueError(
            "Annotation mapping does not match dataset."
        )

    df["human_proposal_function"] = (
        df["validation_id"].map(function_map)
    )

    df["human_proposal_label"] = (
        df["human_proposal_function"] == "Proposal"
    ).astype(int)

    df["annotation_status"] = "User-approved"

    df["annotation_review_note"] = (
        "User-approved annotation; P094 corrected because "
        "the recommendation occurs in the next message."
    )

    print("All 100 annotations assigned.")
    print("P094 correction: Other (0).")

    # --------------------------------------------------
    # STEP 3: VALIDATE MODEL PREDICTIONS
    # --------------------------------------------------

    print("\n[3/7] Checking model prediction columns...")

    model_columns = {
        "V5.3": "proposal_indicator_v5_3",
        "V5.5.4": "proposal_indicator_v5_5_4",
        "V5.5.5": "proposal_indicator_v5_5_5",
        "V5.5.6": "proposal_indicator_v5_5_6"
    }

    for version, column in model_columns.items():

        if column not in df.columns:
            raise ValueError(
                f"Missing prediction column: {column}"
            )

        if df[column].isna().any():
            raise ValueError(
                f"Missing predictions in {version}"
            )

        if not df[column].isin([0, 1]).all():
            raise ValueError(
                f"Invalid predictions in {version}"
            )

    print("All four model versions passed validation.")

    # --------------------------------------------------
    # STEP 4: CALCULATE METRICS
    # --------------------------------------------------

    print("\n[4/7] Calculating evaluation metrics...")

    actual = df["human_proposal_label"]

    comparison = {}

    for version, column in model_columns.items():

        comparison[version] = calculate_metrics(
            actual,
            df[column]
        )

    # --------------------------------------------------
    # STEP 5: SAVE REFERENCE DATASET
    # --------------------------------------------------

    print("\n[5/7] Saving corrected reference dataset...")

    df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------
    # STEP 6: GENERATE REPORT
    # --------------------------------------------------

    print("\n[6/7] Generating corrected comparison report...")

    report = {
        "evaluation": "V5.5 Proposal Detection",
        "sample_size": len(df),
        "annotation_status": "User-approved",
        "corrections": {
            "P094": {
                "function": "Other",
                "binary_label": 0,
                "reason": (
                    "The recommendation belongs to the next "
                    "message, not the current message."
                )
            }
        },
        "human_function_distribution": {
            str(k): int(v)
            for k, v in
            df["human_proposal_function"].value_counts().items()
        },
        "human_binary_distribution": {
            str(k): int(v)
            for k, v in
            actual.value_counts().items()
        },
        "model_comparison": comparison,
        "sampling_note": (
            "The 100-example sample was stratified using V5.3 "
            "prediction groups. Metrics describe this sample "
            "and are not unbiased corpus-wide estimates."
        ),
        "annotation_note": (
            "Annotations were approved by the user from "
            "assistant-proposed labels. Independent "
            "double-annotation is pending."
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

    # --------------------------------------------------
    # STEP 7: DISPLAY RESULTS
    # --------------------------------------------------

    print("\n[7/7] EVALUATION COMPLETED")

    print("\nHUMAN FUNCTION DISTRIBUTION:")

    print(
        df["human_proposal_function"].value_counts()
    )

    print("\nHUMAN BINARY DISTRIBUTION:")

    print(
        actual.value_counts().sort_index()
    )

    print("\nMODEL COMPARISON:")

    for version, metrics in comparison.items():

        print(f"\n{version}")

        for key, value in metrics.items():

            print(f"{key}: {value}")

    print("\nOUTPUT FILES:")
    print(OUTPUT_CSV)
    print(OUTPUT_JSON)

    print("\nOriginal model prediction files remain unchanged.")

    print(
        "\nNOTE: These metrics describe the reviewed 100-example "
        "sample, not unbiased whole-corpus performance."
    )


if __name__ == "__main__":
    main()
