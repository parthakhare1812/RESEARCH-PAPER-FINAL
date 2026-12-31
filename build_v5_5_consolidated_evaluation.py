
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "Dialogue_Summarization" / "analysis"


# ============================================================
# INPUT FILES
# ============================================================

VALIDATION_PATH = ANALYSIS / "v5_3_independent_proposal_reannotation_completed.csv"
MANUAL_PATH = ANALYSIS / "v5_5_manual_annotation_template.csv"

V551_PATH = ANALYSIS / "message_information_features_v5_5_1_pilot.csv"
V552_PATH = ANALYSIS / "message_information_features_v5_5_2_pilot.csv"
V553_PATH = ANALYSIS / "message_information_features_v5_5_3_pilot.csv"
V554_PATH = ANALYSIS / "message_information_features_v5_5_4_pilot.csv"

V54_CONTEXT_PATH = ANALYSIS / "message_information_features_v5_4.csv"


# ============================================================
# OUTPUT FILES
# ============================================================

OUTPUT_CSV = ANALYSIS / "v5_5_consolidated_evaluation_100.csv"
OUTPUT_JSON = ANALYSIS / "v5_5_consolidated_evaluation_report.json"


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def load_csv(path, name):

    if not path.exists():
        raise FileNotFoundError(f"{name} not found: {path}")

    df = pd.read_csv(path, encoding="utf-8-sig")

    if "validation_id" in df.columns:
        if df["validation_id"].duplicated().any():
            raise ValueError(f"Duplicate validation IDs in {name}.")

    return df


def merge_prediction(
    result,
    path,
    source_column,
    output_column,
    version_name,
    function_column=None
):

    df = load_csv(path, version_name)

    if source_column not in df.columns:
        raise ValueError(
            f"{source_column} missing from {version_name}."
        )

    selected_columns = ["validation_id", source_column]

    if function_column and function_column in df.columns:
        selected_columns.append(function_column)

    selected = df[selected_columns].copy()

    rename_columns = {
        source_column: output_column
    }

    if function_column and function_column in selected.columns:
        rename_columns[function_column] = (
            "function_" + output_column
        )

    selected = selected.rename(columns=rename_columns)

    result = result.merge(
        selected,
        on="validation_id",
        how="left",
        validate="one_to_one"
    )

    print(f"{version_name}: predictions merged.")

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("V5.5 CONSOLIDATED PROPOSAL EVALUATION")
    print("=" * 75)

    # --------------------------------------------------------
    # STEP 1: Load validation examples
    # --------------------------------------------------------

    print("\n[1/7] Loading validation dataset...")

    validation = load_csv(
        VALIDATION_PATH,
        "Validation dataset"
    )

    if len(validation) != 100:
        raise ValueError(
            f"Expected 100 examples, found {len(validation)}."
        )

    if "validation_id" not in validation.columns:
        raise ValueError("validation_id column missing.")

    result = validation.copy()

    print(f"Validation examples: {len(result)}")

    # --------------------------------------------------------
    # STEP 2: Recover V5.3 baseline
    # --------------------------------------------------------

    print("\n[2/7] Recovering V5.3 baseline...")

    v551 = load_csv(V551_PATH, "V5.5.1 pilot")

    required_baseline = [
        "validation_id",
        "proposal_indicator_v5_3"
    ]

    if not all(
        column in v551.columns
        for column in required_baseline
    ):
        raise ValueError("V5.3 baseline columns missing.")

    baseline = v551[required_baseline].copy()

    baseline = baseline.rename(
        columns={
            "proposal_indicator_v5_3": "prediction_v5_3"
        }
    )

    result = result.merge(
        baseline,
        on="validation_id",
        how="left",
        validate="one_to_one"
    )

    print("V5.3 baseline recovered.")

    # --------------------------------------------------------
    # STEP 3: Merge experimental predictions
    # --------------------------------------------------------

    print("\n[3/7] Merging experimental predictions...")

    result = merge_prediction(
        result,
        V552_PATH,
        "proposal_indicator_v5_5_2",
        "prediction_v5_5_2",
        "V5.5.2",
        "proposal_function_v5_5_2"
    )

    result = merge_prediction(
        result,
        V553_PATH,
        "proposal_indicator_v5_5_3",
        "prediction_v5_5_3",
        "V5.5.3",
        "proposal_function_v5_5_3"
    )

    result = merge_prediction(
        result,
        V554_PATH,
        "proposal_indicator_v5_5_4",
        "prediction_v5_5_4",
        "V5.5.4",
        "proposal_function_v5_5_4"
    )

    # --------------------------------------------------------
    # STEP 4: Add original message context
    # --------------------------------------------------------

    print("\n[4/7] Adding message context...")

    context = load_csv(
        V54_CONTEXT_PATH,
        "V5.4 full message context"
    )

    context_columns = [
        "conversation_id",
        "message_position",
        "speaker",
        "message",
        "previous_message",
        "next_message"
    ]

    missing = [
        column for column in context_columns
        if column not in context.columns
    ]

    if missing:
        raise ValueError(
            f"Missing context columns: {missing}"
        )

    keys = [
        "conversation_id",
        "message_position"
    ]

    if context.duplicated(keys).any():
        raise ValueError("Duplicate V5.4 context keys.")

    context = context[context_columns].rename(
        columns={
            "speaker": "context_speaker",
            "message": "context_message",
            "previous_message": "context_previous_message",
            "next_message": "context_next_message"
        }
    )

    result = result.merge(
        context,
        on=keys,
        how="left",
        validate="one_to_one"
    )

    if result["context_message"].isna().any():
        raise ValueError(
            "Some validation examples could not be matched."
        )

    if "message" in result.columns:

        message_match = (
            result["message"].fillna("").astype(str)
            == result["context_message"].fillna("").astype(str)
        )

        if not message_match.all():
            raise ValueError(
                "Validation messages differ from V5.4 context."
            )

    print("All message contexts matched successfully.")

    # --------------------------------------------------------
    # STEP 5: Add manual annotation fields
    # --------------------------------------------------------

    print("\n[5/7] Adding manual annotation fields...")

    manual = load_csv(
        MANUAL_PATH,
        "V5.5 manual annotation template"
    )

    manual_columns = [
        "validation_id",
        "manual_proposal_label",
        "review_notes",
        "proposal_function",
        "annotation_status"
    ]

    missing = [
        column for column in manual_columns
        if column not in manual.columns
    ]

    if missing:
        raise ValueError(
            f"Missing manual annotation columns: {missing}"
        )

    manual = manual[manual_columns].copy()

    # Remove existing annotation columns from validation
    # to avoid _x and _y suffix collisions.

    result = result.drop(
        columns=[
            "manual_proposal_label",
            "review_notes",
            "proposal_function",
            "annotation_status"
        ],
        errors="ignore"
    )

    result = result.merge(
        manual,
        on="validation_id",
        how="left",
        validate="one_to_one"
    )

    # Explicitly use object/string-compatible columns.
    # This prevents float64 assignment errors.

    string_columns = [
        "manual_proposal_label",
        "review_notes",
        "proposal_function",
        "annotation_status"
    ]

    for column in string_columns:
        result[column] = result[column].astype("object")

    # --------------------------------------------------------
    # Preserve explicitly user-confirmed annotations
    # --------------------------------------------------------

    confirmed_labels = {
        "P001": ("0", "Other"),
        "P002": ("1", "Proposal"),
        "P003": ("0", "Other")
    }

    for validation_id, values in confirmed_labels.items():

        binary_label, function = values

        mask = result["validation_id"] == validation_id

        if mask.any():

            result.loc[
                mask,
                "manual_proposal_label"
            ] = binary_label

            result.loc[
                mask,
                "proposal_function"
            ] = function

            result.loc[
                mask,
                "annotation_status"
            ] = "User-confirmed"

            result.loc[
                mask,
                "review_notes"
            ] = (
                "Judgment confirmed by user during earlier review."
            )

    result["annotation_status"] = (
        result["annotation_status"].fillna("Pending")
    )

    print("Manual annotation columns prepared.")

    # --------------------------------------------------------
    # STEP 6: Validate predictions and compare versions
    # --------------------------------------------------------

    print("\n[6/7] Validating predictions...")

    prediction_columns = [
        "prediction_v5_3",
        "prediction_v5_5_2",
        "prediction_v5_5_3",
        "prediction_v5_5_4"
    ]

    for column in prediction_columns:

        result[column] = pd.to_numeric(
            result[column],
            errors="coerce"
        )

        if result[column].isna().any():
            raise ValueError(
                f"Missing predictions in {column}."
            )

        if not result[column].isin([0, 1]).all():
            raise ValueError(
                f"Invalid binary predictions in {column}."
            )

    result["changed_vs_v5_3_v5_5_2"] = (
        result["prediction_v5_3"]
        != result["prediction_v5_5_2"]
    )

    result["changed_vs_v5_3_v5_5_3"] = (
        result["prediction_v5_3"]
        != result["prediction_v5_5_3"]
    )

    result["changed_vs_v5_3_v5_5_4"] = (
        result["prediction_v5_3"]
        != result["prediction_v5_5_4"]
    )

    # --------------------------------------------------------
    # STEP 7: Save consolidated outputs
    # --------------------------------------------------------

    print("\n[7/7] Saving consolidated dataset...")

    result.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    report = {

        "dataset": "V5.5 Consolidated Proposal Evaluation",

        "examples": int(len(result)),

        "unique_validation_ids": int(
            result["validation_id"].nunique()
        ),

        "annotation_status": {
            str(key): int(value)
            for key, value in (
                result["annotation_status"]
                .value_counts()
                .to_dict()
                .items()
            )
        },

        "predicted_proposals": {
            column: int(result[column].sum())
            for column in prediction_columns
        },

        "changed_predictions_vs_v5_3": {
            "V5.5.2": int(
                result["changed_vs_v5_3_v5_5_2"].sum()
            ),
            "V5.5.3": int(
                result["changed_vs_v5_3_v5_5_3"].sum()
            ),
            "V5.5.4": int(
                result["changed_vs_v5_3_v5_5_4"].sum()
            )
        },

        "human_annotation_completed": False,

        "note": (
            "Experimental predictions consolidated. "
            "Only three explicitly user-confirmed labels "
            "are populated as confirmed. Other labels remain "
            "pending human review. No accuracy metrics are claimed."
        )
    }

    OUTPUT_JSON.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("CONSOLIDATION COMPLETED SUCCESSFULLY")
    print("=" * 75)

    print("\nTOTAL EXAMPLES:", len(result))

    print(
        "UNIQUE VALIDATION IDS:",
        result["validation_id"].nunique()
    )

    print("\nANNOTATION STATUS:")

    print(
        result["annotation_status"]
        .value_counts()
        .to_string()
    )

    print("\nPREDICTED PROPOSALS:")

    for column in prediction_columns:
        print(f"{column}: {int(result[column].sum())}")

    print("\nCHANGED PREDICTIONS VS V5.3:")

    print(
        "V5.5.2:",
        int(result["changed_vs_v5_3_v5_5_2"].sum())
    )

    print(
        "V5.5.3:",
        int(result["changed_vs_v5_3_v5_5_3"].sum())
    )

    print(
        "V5.5.4:",
        int(result["changed_vs_v5_3_v5_5_4"].sum())
    )

    print("\nOUTPUT FILES:")
    print(OUTPUT_CSV)
    print(OUTPUT_JSON)

    print("\nOriginal prediction files remain unchanged.")
    print("Unreviewed annotations remain pending.")
    print("No unverified accuracy metrics have been generated.")


if __name__ == "__main__":
    main()
