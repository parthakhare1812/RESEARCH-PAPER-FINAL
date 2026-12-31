
from pathlib import Path
import pandas as pd

BASE = Path("Dialogue_Summarization")
ANALYSIS = BASE / "analysis"

INPUT_FILE = (
    ANALYSIS /
    "v5_5_7_independent_validation_predictions_300.csv"
)

OUTPUT_FILE = (
    ANALYSIS /
    "v5_5_7_blind_annotation_sheet_300.csv"
)

GUIDELINE_FILE = (
    ANALYSIS /
    "v5_5_7_independent_annotation_guidelines.txt"
)

print("=" * 70)
print("PREPARING BLIND HUMAN ANNOTATION")
print("=" * 70)

df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")

if len(df) != 300:
    raise ValueError("Expected exactly 300 examples.")

if df["validation_id"].nunique() != 300:
    raise ValueError("Duplicate validation IDs detected.")

columns = [
    "validation_id",
    "conversation_id",
    "message_position",
    "speaker",
    "previous_message",
    "message",
    "next_message"
]

missing = [c for c in columns if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

annotation = df[columns].copy()

annotation = annotation.rename(
    columns={
        "message": "current_message"
    }
)

annotation["manual_proposal_label"] = pd.NA
annotation["human_proposal_function"] = pd.NA
annotation["ambiguous"] = pd.NA
annotation["review_notes"] = pd.NA
annotation["annotation_status"] = "Pending"

# Shuffle the order without changing the permanent validation IDs.
annotation = annotation.sample(
    frac=1,
    random_state=20261221
).reset_index(drop=True)

annotation.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

guidelines = """
V5.5.7 INDEPENDENT VALIDATION - HUMAN ANNOTATION GUIDELINES

Purpose:
Independently annotate 300 previously unseen dialogue messages.

IMPORTANT:
Do not access model predictions while annotating.
Judge each current message using its conversational context.

1. PROPOSAL (binary label 1)
The current message introduces, recommends, invites,
encourages, or directs someone toward a possible action.

2. ACCEPTANCE (binary label 0)
The message agrees to or accepts an earlier suggestion.

3. COMMITMENT (binary label 0)
The speaker states an intention or promise to perform
an action themselves.

4. CONVERSATIONAL TRANSITION (binary label 0)
The message primarily moves the conversation forward,
ends it, or changes the topic without proposing a new action.

5. OTHER (binary label 0)
Questions seeking information, opinions, descriptions,
reactions, and messages without a proposal function.

6. AMBIGUOUS
Use this when the available context is insufficient
to make a reliable judgment.

Annotation procedure:
- Read previous_message, current_message and next_message.
- Classify the function of current_message only.
- Do not assign a proposal because the next message
  contains a suggestion.
- A message may contain multiple conversational functions.
  Record Proposal if it genuinely introduces an actionable
  suggestion, even if another function is also present.
- Do not confuse a commitment with a proposal.
- Do not classify every use of "चलो" as a proposal.

Allowed human_proposal_function values:
Proposal
Acceptance
Commitment
Conversational Transition
Other

Allowed manual_proposal_label values:
1 = Proposal
0 = Not a proposal

For ambiguous examples:
- Set ambiguous = Yes.
- Leave the binary label and function blank until adjudication.

Complete review_notes where clarification is needed.
Change annotation_status to Completed after annotation.
"""

GUIDELINE_FILE.write_text(
    guidelines.strip(),
    encoding="utf-8"
)

print("\nBLIND ANNOTATION SHEET CREATED")

print("Examples:", len(annotation))
print("Unique IDs:", annotation["validation_id"].nunique())
print("Initial status:", annotation["annotation_status"].value_counts().to_dict())

print("\nFiles:")
print(OUTPUT_FILE)
print(GUIDELINE_FILE)

print("\nModel predictions are excluded from the annotation sheet.")
print("Frozen prediction file remains unchanged.")

print("=" * 70)
