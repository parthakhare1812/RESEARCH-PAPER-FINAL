
from pathlib import Path
import pandas as pd

BASE = Path("Dialogue_Summarization")
ANALYSIS = BASE / "analysis"

V54_FILE = ANALYSIS / "message_information_features_v5_4.csv"
REFERENCE_FILE = ANALYSIS / "v5_5_7_human_reference_evaluation_100.csv"

OUTPUT_FILE = ANALYSIS / "v5_5_7_independent_validation_sample_300.csv"

RANDOM_SEED = 20261221
SAMPLE_PER_GROUP = 150

print("=" * 70)
print("CREATING INDEPENDENT VALIDATION SAMPLE")
print("=" * 70)

print("\n[1] Loading previous reference conversations...")
reference = pd.read_csv(REFERENCE_FILE, usecols=["conversation_id"])
old_ids = set(reference["conversation_id"].astype(str).unique())

print("Excluded previous conversations:", len(old_ids))

print("\n[2] Loading V5.4 message-level dataset...")
data = pd.read_csv(V54_FILE, low_memory=False)

required = [
    "conversation_id",
    "message_position",
    "speaker",
    "message",
    "previous_message",
    "next_message",
    "proposal_indicator"
]

missing = [column for column in required if column not in data.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

data = data[required].copy()
data["conversation_id"] = data["conversation_id"].astype(str)

data = data[~data["conversation_id"].isin(old_ids)].copy()

data["proposal_indicator"] = pd.to_numeric(
    data["proposal_indicator"], errors="coerce"
)

data = data[data["proposal_indicator"].isin([0, 1])].copy()
data["proposal_indicator"] = data["proposal_indicator"].astype(int)

print("\n[3] Fresh population")
print("Messages:", len(data))
print("Conversations:", data["conversation_id"].nunique())

print("\n[4] Selecting one candidate message per conversation")

# Randomly select one message from each conversation.
one_per_conversation = (
    data.sample(frac=1, random_state=RANDOM_SEED)
    .drop_duplicates(subset=["conversation_id"])
    .copy()
)

positive = one_per_conversation[
    one_per_conversation["proposal_indicator"] == 1
]

negative = one_per_conversation[
    one_per_conversation["proposal_indicator"] == 0
]

print("Unique conversations with V5.4 positive candidate:", len(positive))
print("Unique conversations with V5.4 negative candidate:", len(negative))

if len(positive) < SAMPLE_PER_GROUP:
    raise ValueError("Insufficient positive conversations.")

if len(negative) < SAMPLE_PER_GROUP:
    raise ValueError("Insufficient negative conversations.")

print("\n[5] Sampling 150 conversations per group")

positive_sample = positive.sample(
    n=SAMPLE_PER_GROUP,
    random_state=RANDOM_SEED
)

negative_sample = negative.sample(
    n=SAMPLE_PER_GROUP,
    random_state=RANDOM_SEED
)

sample = pd.concat(
    [positive_sample, negative_sample],
    ignore_index=True
)

sample = sample.sample(
    frac=1,
    random_state=RANDOM_SEED
).reset_index(drop=True)

sample.insert(
    0,
    "validation_id",
    [f"IV{i:03d}" for i in range(1, len(sample) + 1)]
)

sample = sample.rename(
    columns={"proposal_indicator": "sampling_stratum_v5_4"}
)

sample["manual_proposal_label"] = pd.NA
sample["human_proposal_function"] = pd.NA
sample["review_notes"] = pd.NA
sample["annotation_status"] = "Pending"

print("\n[6] Validating sample")

print("Total examples:", len(sample))
print("Unique conversations:", sample["conversation_id"].nunique())

print("\nSampling strata:")
print(sample["sampling_stratum_v5_4"].value_counts().sort_index())

if len(sample) != 300:
    raise ValueError("Incorrect sample size.")

if sample["conversation_id"].nunique() != 300:
    raise ValueError("Duplicate conversations detected.")

if set(sample["conversation_id"]) & old_ids:
    raise ValueError("Previous pilot conversation leakage detected.")

if not (sample["annotation_status"] == "Pending").all():
    raise ValueError("Unexpected annotation status.")

print("\n[7] Saving independent sample...")
sample.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

print("\nINDEPENDENT SAMPLE CREATED SUCCESSFULLY")
print("Output:", OUTPUT_FILE.resolve())
print("Total messages:", len(sample))
print("Unique conversations:", sample["conversation_id"].nunique())
print("Previous pilot overlap: 0")
print("Annotations: Pending")

print("\n" + "=" * 70)
