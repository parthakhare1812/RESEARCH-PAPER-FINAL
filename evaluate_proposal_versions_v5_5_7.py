
import json
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

ANALYSIS_DIR = (
    BASE_DIR /
    "Dialogue_Summarization" /
    "analysis"
)

INPUT_FILE = (
    ANALYSIS_DIR /
    "v5_5_human_reference_evaluation_100.csv"
)

V5_5_7_FILE = (
    ANALYSIS_DIR /
    "message_information_features_v5_5_7_pilot.csv"
)

OUTPUT_CSV = (
    ANALYSIS_DIR /
    "v5_5_7_human_reference_evaluation_100.csv"
)

OUTPUT_JSON = (
    ANALYSIS_DIR /
    "v5_5_7_model_comparison_report.json"
)


MODEL_COLUMNS = {
    "V5.3": "proposal_indicator_v5_3",
    "V5.5.4": "proposal_indicator_v5_5_4",
    "V5.5.5": "proposal_indicator_v5_5_5",
    "V5.5.6": "proposal_indicator_v5_5_6",
    "V5.5.7": "proposal_indicator_v5_5_7"
}


def calculate_metrics(actual, predicted):

    actual = actual.astype(int)
    predicted = predicted.astype(int)

    tp = int(
        ((actual == 1) & (predicted == 1)).sum()
    )

    tn = int(
        ((actual == 0) & (predicted == 0)).sum()
    )

    fp = int(
        ((actual == 0) & (predicted == 1)).sum()
    )

    fn = int(
        ((actual == 1) & (predicted == 0)).sum()
    )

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

    print("=" * 70)
    print("V5.5.7 - FIVE-VERSION HUMAN REFERENCE EVALUATION")
    print("=" * 70)

    # --------------------------------------------------
    # STEP 1: LOAD CORRECTED REFERENCE DATASET
    # --------------------------------------------------

    print("\n[1/7] Loading corrected human reference dataset...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    reference_df = pd.read_csv(INPUT_FILE)

    if len(reference_df) != 100:
        raise ValueError(
            f"Expected 100 reference examples, found {len(reference_df)}"
        )

    if reference_df["validation_id"].nunique() != 100:
        raise ValueError(
            "Reference validation IDs are not unique."
        )

    print("Loaded 100 corrected reference examples.")

    # --------------------------------------------------
    # STEP 2: LOAD V5.5.7 PREDICTIONS
    # --------------------------------------------------

    print("\n[2/7] Loading V5.5.7 predictions...")

    if not V5_5_7_FILE.exists():
        raise FileNotFoundError(V5_5_7_FILE)

    v57_df = pd.read_csv(V5_5_7_FILE)

    if len(v57_df) != 100:
        raise ValueError(
            f"Expected 100 V5.5.7 examples, found {len(v57_df)}"
        )

    if v57_df["validation_id"].nunique() != 100:
        raise ValueError(
            "V5.5.7 validation IDs are not unique."
        )

    print("Loaded 100 V5.5.7 predictions.")

    # --------------------------------------------------
    # STEP 3: MERGE PREDICTIONS
    # --------------------------------------------------

    print("\n[3/7] Matching V5.5.7 predictions...")

    required_v57_columns = [
        "validation_id",
        "proposal_indicator_v5_5_7",
        "proposal_function_v5_5_7",
        "proposal_decision_reason_v5_5_7",
        "proposal_ambiguous_v5_5_7"
    ]

    missing = [
        column for column in required_v57_columns
        if column not in v57_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing V5.5.7 columns: {missing}"
        )

    v57_predictions = v57_df[required_v57_columns].copy()

    df = reference_df.merge(
        v57_predictions,
        on="validation_id",
        how="left",
        validate="one_to_one"
    )

    if df["proposal_indicator_v5_5_7"].isna().any():
        raise ValueError(
            "Some V5.5.7 predictions could not be matched."
        )

    print("All 100 predictions matched successfully.")

    # --------------------------------------------------
    # STEP 4: VALIDATE ALL MODEL PREDICTIONS
    # --------------------------------------------------

    print("\n[4/7] Validating five model versions...")

    for version, column in MODEL_COLUMNS.items():

        if column not in df.columns:
            raise ValueError(
                f"Missing prediction column for {version}: {column}"
            )

        if df[column].isna().any():
            raise ValueError(
                f"Missing predictions in {version}"
            )

        if not df[column].isin([0, 1]).all():
            raise ValueError(
                f"Invalid binary predictions in {version}"
            )

    print("All five model versions passed validation.")

    # --------------------------------------------------
    # STEP 5: CALCULATE METRICS
    # --------------------------------------------------

    print("\n[5/7] Calculating evaluation metrics...")

    actual = df["human_proposal_label"].astype(int)

    comparison = {}

    for version, column in MODEL_COLUMNS.items():

        comparison[version] = calculate_metrics(
            actual,
            df[column]
        )

    # --------------------------------------------------
    # STEP 6: SAVE RESULTS
    # --------------------------------------------------

    print("\n[6/7] Saving V5.5.7 evaluation outputs...")

    df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    report = {

        "evaluation": "V5.5.7 Five-Version Comparison",

        "sample_size": len(df),

        "reference_status": "User-approved, P094 corrected",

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
            "The reference labels were approved from "
            "assistant-proposed annotations and have not "
            "been independently double-annotated."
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

    print("\nHUMAN REFERENCE DISTRIBUTION:")

    print(
        df["human_proposal_function"].value_counts()
    )

    print("\nMODEL COMPARISON:")

    for version, metrics in comparison.items():

        print(f"\n{version}")

        for key, value in metrics.items():

            print(f"{key}: {value}")

    print("\nOUTPUT FILES:")

    print(OUTPUT_CSV)
    print(OUTPUT_JSON)

    print("\nAll previous model prediction files remain unchanged.")

    print(
        "\nNOTE: Results describe the reviewed 100-example sample."
    )


if __name__ == "__main__":
    main()
