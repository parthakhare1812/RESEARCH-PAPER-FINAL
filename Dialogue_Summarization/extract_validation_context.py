
import argparse
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

REVIEW_FILE = (
    PROJECT_DIR
    / "analysis"
    / "v4_manual_validation_first_pass_review.csv"
)

TRAIN_FILE = (
    PROJECT_DIR
    / "data"
    / "train_conversations.csv"
)

OUTPUT_FILE = (
    PROJECT_DIR
    / "analysis"
    / "v4_context_review.csv"
)


def main():
    parser = argparse.ArgumentParser(
        description="Join reviewed validation rows to source conversations."
    )
    parser.add_argument(
        "--confirm-private-export",
        action="store_true",
        help="confirm exporting raw messages, conversations, and identifiers",
    )
    args = parser.parse_args()
    if not args.confirm_private_export:
        parser.error(
            "this writes private validation data; pass "
            "--confirm-private-export only when intentionally exporting it"
        )

    for file_path in [REVIEW_FILE, TRAIN_FILE]:
        if not file_path.exists():
            raise FileNotFoundError(
                f"File not found: {file_path}"
            )

    review = pd.read_csv(
        REVIEW_FILE,
        dtype={"conversation_id": str}
    )

    train = pd.read_csv(
        TRAIN_FILE,
        dtype={"conversation_id": str}
    )

    required_review = {
        "conversation_id",
        "message_position",
        "speaker",
        "message",
        "validation_feature",
        "automatic_detection",
        "manual_label",
        "review_notes"
    }

    required_train = {
        "conversation_id",
        "conversation"
    }

    if not required_review.issubset(review.columns):
        raise ValueError(
            "Review CSV is missing required columns."
        )

    if not required_train.issubset(train.columns):
        raise ValueError(
            "Training CSV is missing required columns."
        )

    train = train[
        ["conversation_id", "conversation"]
    ].drop_duplicates("conversation_id")

    result = review.merge(
        train,
        on="conversation_id",
        how="left",
        validate="many_to_one",
        indicator=True
    )

    missing = result["_merge"] != "both"

    if missing.any():
        missing_ids = (
            result.loc[missing, "conversation_id"]
            .drop_duplicates()
            .tolist()
        )

        raise ValueError(
            f"{len(missing_ids)} conversation IDs "
            "were not found in training data. "
            f"Examples: {missing_ids[:10]}"
        )

    result = result.drop(columns=["_merge"])

    result = result[
        [
            "conversation_id",
            "message_position",
            "speaker",
            "message",
            "validation_feature",
            "automatic_detection",
            "manual_label",
            "review_notes",
            "conversation"
        ]
    ]

    result.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("Context extraction completed.")
    print(f"Sample rows: {len(result)}")
    print(
        "Unique conversations:",
        result["conversation_id"].nunique()
    )
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
