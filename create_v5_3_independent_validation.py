
import re
from pathlib import Path

import pandas as pd


# ==================================================
# 1. PROJECT PATHS
# ==================================================

CURRENT_DIR = Path(__file__).resolve().parent

PROJECT_DIR = (
    CURRENT_DIR
    if (CURRENT_DIR / "data").exists()
    else CURRENT_DIR / "Dialogue_Summarization"
)

DATA_DIR = PROJECT_DIR / "data"
ANALYSIS_DIR = PROJECT_DIR / "analysis"

FEATURE_FILE = ANALYSIS_DIR / "message_information_features_v5_3.csv"
TRAIN_FILE = DATA_DIR / "train_conversations.csv"

OUTPUT_FILE = ANALYSIS_DIR / "v5_3_independent_proposal_validation.csv"

ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

if not FEATURE_FILE.exists():
    raise FileNotFoundError(f"V5.3 feature file not found: {FEATURE_FILE}")

if not TRAIN_FILE.exists():
    raise FileNotFoundError(f"Training dataset not found: {TRAIN_FILE}")


# ==================================================
# 2. CONFIGURATION
# ==================================================

RANDOM_SEED = 42
SAMPLES_PER_GROUP = 50

MESSAGE_PATTERN = re.compile(
    r"(User|Assistant):\s*(.*?)(?=\n(?:User|Assistant):|$)",
    re.DOTALL
)


# ==================================================
# 3. LOAD FILES
# ==================================================

features_df = pd.read_csv(
    FEATURE_FILE,
    dtype={"conversation_id": str}
)

train_df = pd.read_csv(
    TRAIN_FILE,
    dtype={"conversation_id": str}
)

required_feature_columns = {
    "conversation_id",
    "message_position",
    "speaker",
    "message",
    "proposal_indicator"
}

required_train_columns = {
    "conversation_id",
    "conversation"
}

if not required_feature_columns.issubset(features_df.columns):
    raise ValueError(
        "V5.3 CSV is missing required columns: "
        f"{required_feature_columns - set(features_df.columns)}"
    )

if not required_train_columns.issubset(train_df.columns):
    raise ValueError(
        "Training CSV is missing required columns: "
        f"{required_train_columns - set(train_df.columns)}"
    )


# ==================================================
# 4. CHECK DATA INTEGRITY
# ==================================================

if features_df["conversation_id"].isna().any():
    raise ValueError("Missing conversation IDs in V5.3 file.")

if train_df["conversation_id"].isna().any():
    raise ValueError("Missing conversation IDs in training file.")

if features_df.duplicated(
    ["conversation_id", "message_position"]
).any():
    raise ValueError("Duplicate message positions found in V5.3 file.")

if train_df["conversation_id"].duplicated().any():
    raise ValueError("Duplicate conversation IDs found in training file.")

features_df["message_position"] = pd.to_numeric(
    features_df["message_position"],
    errors="raise"
).astype(int)

features_df["proposal_indicator"] = pd.to_numeric(
    features_df["proposal_indicator"],
    errors="raise"
).astype(int)


# ==================================================
# 5. CREATE CONVERSATION LOOKUP
# ==================================================

conversation_lookup = dict(
    zip(
        train_df["conversation_id"],
        train_df["conversation"]
    )
)


# ==================================================
# 6. VERIFY MESSAGE POSITIONS AND TEXT
# ==================================================

validated_records = []

for _, row in features_df.iterrows():

    conversation_id = row["conversation_id"]

    if conversation_id not in conversation_lookup:
        raise ValueError(
            f"Conversation not found: {conversation_id}"
        )

    conversation = str(conversation_lookup[conversation_id])

    extracted_messages = [
        (speaker, message.strip())
        for speaker, message in MESSAGE_PATTERN.findall(conversation)
        if message.strip()
    ]

    position = int(row["message_position"])

    if position < 1 or position > len(extracted_messages):
        raise ValueError(
            f"Invalid message position: {conversation_id}, {position}"
        )

    original_speaker, original_message = extracted_messages[position - 1]

    if original_speaker != row["speaker"]:
        raise ValueError(
            f"Speaker mismatch: {conversation_id}, position {position}"
        )

    if original_message != str(row["message"]).strip():
        raise ValueError(
            f"Message mismatch: {conversation_id}, position {position}"
        )

    validated_records.append({
        "conversation_id": conversation_id,
        "message_position": position,
        "speaker": original_speaker,
        "message": original_message,
        "proposal_indicator": int(row["proposal_indicator"]),
        "full_conversation": conversation
    })


validated_df = pd.DataFrame(validated_records)


# ==================================================
# 7. SPLIT DETECTED AND NOT-DETECTED MESSAGES
# ==================================================

positive_pool = validated_df[
    validated_df["proposal_indicator"] == 1
].copy()

negative_pool = validated_df[
    validated_df["proposal_indicator"] == 0
].copy()

if len(positive_pool) < SAMPLES_PER_GROUP:
    raise ValueError(
        f"Only {len(positive_pool)} detected messages available."
    )

if len(negative_pool) < SAMPLES_PER_GROUP:
    raise ValueError(
        f"Only {len(negative_pool)} non-detected messages available."
    )


# ==================================================
# 8. RANDOM SAMPLING
# ==================================================

positive_sample = positive_pool.sample(
    n=SAMPLES_PER_GROUP,
    random_state=RANDOM_SEED
)

negative_sample = negative_pool.sample(
    n=SAMPLES_PER_GROUP,
    random_state=RANDOM_SEED
)

positive_sample["sample_group"] = "Detected"
negative_sample["sample_group"] = "Not_Detected"

sample_df = pd.concat(
    [positive_sample, negative_sample],
    ignore_index=True
)

sample_df = sample_df.sample(
    frac=1,
    random_state=RANDOM_SEED
).reset_index(drop=True)


# ==================================================
# 9. PREPARE ANNOTATION COLUMNS
# ==================================================

sample_df.insert(
    0,
    "validation_id",
    [f"P{i:03d}" for i in range(1, len(sample_df) + 1)]
)

sample_df["manual_proposal_label"] = ""
sample_df["review_notes"] = ""

sample_df = sample_df[
    [
        "validation_id",
        "conversation_id",
        "message_position",
        "speaker",
        "message",
        "full_conversation",
        "proposal_indicator",
        "sample_group",
        "manual_proposal_label",
        "review_notes"
    ]
]


# ==================================================
# 10. FINAL INTEGRITY CHECKS
# ==================================================

if len(sample_df) != 100:
    raise ValueError("The final validation sample does not contain 100 rows.")

if sample_df["conversation_id"].isna().any():
    raise ValueError("Missing conversation IDs in final sample.")

if sample_df["message"].isna().any():
    raise ValueError("Missing messages in final sample.")

if sample_df["manual_proposal_label"].notna().sum() != 100:
    raise ValueError("Manual annotation column was not initialized correctly.")


# ==================================================
# 11. SAVE VALIDATION SAMPLE
# ==================================================

sample_df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# 12. DISPLAY REPORT
# ==================================================

print("\nV5.3 INDEPENDENT PROPOSAL VALIDATION\n")

print("Total conversations:", len(train_df))
print("Total messages:", len(features_df))
print("Verified messages:", len(validated_df))

print("\nSampling report:")
print("Detected pool:", len(positive_pool))
print("Not-detected pool:", len(negative_pool))

print("\nSelected sample:")
print(sample_df["sample_group"].value_counts())

print("\nSample integrity:")
print("Total rows:", len(sample_df))
print("Unique validation IDs:", sample_df["validation_id"].nunique())
print("Unique conversation IDs:", sample_df["conversation_id"].nunique())
print("Missing messages:", sample_df["message"].isna().sum())

print("\nSaved file:")
print(OUTPUT_FILE)
