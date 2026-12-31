
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "Dialogue_Summarization" / "analysis"

VALIDATION_PATH = (
    ANALYSIS / "v5_3_independent_proposal_reannotation_completed.csv"
)

V54_PATH = (
    ANALYSIS / "message_information_features_v5_4.csv"
)

V551_PATH = (
    ANALYSIS / "message_information_features_v5_5_1_pilot.csv"
)

OUTPUT_CSV = (
    ANALYSIS / "message_information_features_v5_5_4_pilot.csv"
)

OUTPUT_JSON = (
    ANALYSIS / "message_information_analysis_v5_5_4_pilot.json"
)


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize(value):

    if pd.isna(value):
        return ""

    value = unicodedata.normalize("NFC", str(value))
    value = value.lower()
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def matches(text, patterns):

    return any(
        re.search(pattern, text, flags=re.IGNORECASE)
        for pattern in patterns
    )


# ============================================================
# CLASSIFICATION PATTERNS
# ============================================================

TRANSITION_PATTERNS = [
    r"\bbest of luck\b",
    r"\bgood luck\b",
    r"\bbye\b",
    r"बाद में बात करते हैं",
    r"फिर बात करते हैं",
    r"आराम कर ले",
    r"आराम करो",
    r"शुभकामनाएं",
]


INFORMATION_QUESTION_PATTERNS = [
    r"^क्या हमें\s",
    r"^चलो यार[, ]+तेरा फोन कैसा है",
]


ACCEPTANCE_PATTERNS = [
    r"^(?:हाँ|हां|okay|ok|ठीक है|बिल्कुल)",
    r"तुम कहो तो चलते हैं",
    r"तुम्हारी बात सही है",
    r"मैं भी देखना चाहता हूँ",
    r"चलते हैं तुम्हारे",
    r"चलो वह दूसरी शॉप में",
    r"चलो जल्दी से खींच लेते हैं",
]


COMMITMENT_PATTERNS = [
    r"मैं\s+(?:कल\s+)?(?:बात|मिल|ढूंढ|देख|कर|पता)\w*",
    r"मैं\s*(?:कल\s*)?(?:उनसे|चाचा जी से).{0,35}(?:बात|मिलकर|पता)",
    r"मैं तुम्हारी राह देख रहा हूँ",
    r"मैं ऑर्डर दे देता हूँ",
    r"मैं करता हूँ",
    r"मैं करूँगा",
    r"मैं करूंगा",
    r"मैं कर देती हूँ",
    r"मैं कर देता हूँ",
]


PROPOSAL_PATTERNS = [

    # Explicit Hindi question-based proposals
    r"क्या\s+हम\s+.{1,100}\s+चलें\??",
    r"क्या\s+हम\s+.{1,100}\s+करें\??",
    r"क्या\s+हम\s+.{1,100}\s+जाएं\??",
    r"क्या\s+हम\s+.{1,100}\s+जाएँ\??",

    # Hindi action proposals with optional punctuation
    r"चलो\s*(?:अब\s*)?शुरू करें",
    r"चलो\s*(?:कोई\s*)?और तरीका निकालते हैं",
    r"चलो\s*(?:फिर\s*)?[, ]*(?:bookings|booking|बुकिंग)",
    r"चलो\s*(?:कोई बात नहीं,\s*)?(?:कॉफी|coffee)\s+पीते हैं",
    r"चलो\s+मथुरा",

    # Movie and activity proposals
    r"चलो\s*(?:फिर\s*)?[, ]*(?:कल\s*)?movie देखने चलते हैं",
    r"चलो\s+कोई गेम",
    r"चलो\s+.*(?:खेलते हैं|देखते हैं|सोचते हैं|करते हैं|करें|चलें|जाते हैं|मिलते हैं|पीते हैं|खाते हैं)",

    # Ordering and purchasing proposals
    r"चलो\s*(?:फिर\s*)?[, ]*मंगवा\s+लेते हैं",
    r"चलो\s*(?:फिर\s*)?[, ]*order\s+कर\s+देते हैं",
    r"चलो\s*(?:फिर\s*)?[, ]*ऑर्डर\s+कर\s+देते हैं",
    r"चलो\s*(?:फिर\s*)?[, ]*ऑर्डर\s+करते हैं",
    r"चलो\s*(?:फिर\s*)?[, ]*order\s+करते हैं",

    # General punctuation-tolerant action patterns
    r"चलो\s*(?:फिर\s*)?[, ]+.*(?:कर लेते हैं|कर दें|करते हैं)",
    r"चलो\s+यार,\s*समय बर्बाद ना करें",
    r"चलो\s+यार,\s*थोड़ा और इंतजार कर",
    r"चलो\s+कुछ करना पड़ेगा",

    # Mixed Hindi-English suggestions
    r"चलो\s*,?\s*let'?s\s+go",
    r"चलो\s+.*(?:library|शॉप|shop|मथुरा|movie|पिज़्ज़ा)",
    r"चलो\s+भाई,\s*मिलते हैं स्टेशन पर",
    r"चलो\s+फिर\s+कल",

    # Direct invitations and instructions
    r"तुम\s+बस\s+चलो\s+मेरे\s+साथ",
    r"तुम\s+मेरे\s+साथ\s+चलो",
    r"मेरे\s+साथ\s+चलो",

    # English proposals
    r"\blet'?s\s+go\b",
    r"\blet'?s\s+meet\b",
    r"\blet'?s\s+order\b",
    r"\blet'?s\s+start\b",
    r"\bshall we\s+",
]


WEAK_CUE_PATTERNS = [
    r"चलो",
    r"\blet'?s\b",
    r"\bshall we\b",
    r"आओ",
]


NEXT_ACCEPTANCE_PATTERNS = [
    r"बिल्कुल",
    r"हाँ",
    r"हां",
    r"मैं भी तैयार",
    r"okay",
    r"ठीक है",
    r"मैं excited",
    r"tickets लेते हैं",
    r"हम दोनों मिलकर करेंगे",
    r"मैं आ रहा हूँ",
    r"पक्का",
    r"तैयार हूँ",
    r"अच्छा",
]


# ============================================================
# CLASSIFICATION
# ============================================================

def classify_message(row):

    message = normalize(row.get("message", ""))
    previous = normalize(row.get("previous_message", ""))
    following = normalize(row.get("next_message", ""))

    # 1. Information-seeking questions

    if matches(message, INFORMATION_QUESTION_PATTERNS):

        return (
            "Other",
            0,
            "information_seeking_question",
            0
        )

    # 2. Conversational transitions

    if matches(message, TRANSITION_PATTERNS):

        return (
            "Conversational Transition",
            0,
            "goodwill_or_transition",
            0
        )

    # 3. Acceptance of a previous proposal

    previous_has_proposal = matches(
        previous,
        PROPOSAL_PATTERNS + [
            r"कॉफी पीते हैं",
            r"चलो",
            r"चलते हैं",
            r"देखते हैं और कुछ",
            r"क्या हम",
        ]
    )

    if (
        previous_has_proposal
        and matches(message, ACCEPTANCE_PATTERNS)
    ):

        return (
            "Acceptance",
            0,
            "acceptance_in_context",
            0
        )

    # 4. First-person commitments

    if matches(message, COMMITMENT_PATTERNS):

        return (
            "Commitment",
            0,
            "first_person_commitment",
            0
        )

    # 5. Explicit proposals and invitations

    if matches(message, PROPOSAL_PATTERNS):

        return (
            "Proposal",
            1,
            "explicit_action_or_invitation",
            0
        )

    # 6. Contextual weak proposal cues

    next_message_accepts = matches(
        following,
        NEXT_ACCEPTANCE_PATTERNS
    )

    if (
        matches(message, WEAK_CUE_PATTERNS)
        and next_message_accepts
    ):

        return (
            "Proposal",
            1,
            "weak_invitation_supported_by_next_message",
            0
        )

    # 7. Weak cues without sufficient action information

    if matches(message, WEAK_CUE_PATTERNS):

        return (
            "Other",
            0,
            "weak_cue_without_clear_action",
            1
        )

    # 8. Other

    return (
        "Other",
        0,
        "no_proposal_function_detected",
        0
    )


# ============================================================
# LOAD V5.3 BASELINE
# ============================================================

def load_baseline(validation):

    print("\n[2/6] Recovering V5.3 baseline...")

    baseline = pd.read_csv(
        V551_PATH,
        encoding="utf-8-sig",
        usecols=[
            "validation_id",
            "proposal_indicator_v5_3"
        ]
    )

    if baseline["validation_id"].duplicated().any():

        raise ValueError("Duplicate validation IDs in V5.5.1.")

    validation = validation.drop(
        columns=["proposal_indicator_v5_3"],
        errors="ignore"
    )

    validation = validation.merge(
        baseline,
        on="validation_id",
        how="left",
        validate="one_to_one"
    )

    validation["proposal_indicator_v5_3"] = pd.to_numeric(
        validation["proposal_indicator_v5_3"],
        errors="coerce"
    )

    if validation["proposal_indicator_v5_3"].isna().any():

        raise ValueError("Missing V5.3 baseline predictions.")

    print("V5.3 baseline recovered for all examples.")

    return validation


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("V5.5.4 PUNCTUATION-AWARE PROPOSAL DETECTION - PILOT")
    print("=" * 70)

    # STEP 1: Load validation data

    print("\n[1/6] Loading validation examples...")

    if not VALIDATION_PATH.exists():
        raise FileNotFoundError(VALIDATION_PATH)

    if not V551_PATH.exists():
        raise FileNotFoundError(V551_PATH)

    if not V54_PATH.exists():
        raise FileNotFoundError(V54_PATH)

    validation = pd.read_csv(
        VALIDATION_PATH,
        encoding="utf-8-sig"
    )

    print(f"Validation examples: {len(validation)}")

    validation = load_baseline(validation)

    # STEP 2: Load V5.4 context

    print("\n[3/6] Loading V5.4 message context...")

    v54 = pd.read_csv(
        V54_PATH,
        encoding="utf-8-sig"
    )

    keys = [
        "conversation_id",
        "message_position"
    ]

    required = keys + [
        "speaker",
        "message",
        "previous_message",
        "next_message"
    ]

    missing = [
        column for column in required
        if column not in v54.columns
    ]

    if missing:
        raise ValueError(f"Missing V5.4 columns: {missing}")

    if v54.duplicated(keys).any():
        raise ValueError("Duplicate V5.4 message keys detected.")

    context = v54[required].rename(
        columns={
            "speaker": "speaker_v54",
            "message": "message_v54",
            "previous_message": "previous_message_v54",
            "next_message": "next_message_v54"
        }
    )

    # STEP 3: Match validation examples

    print("\n[4/6] Matching validation examples...")

    merged = validation.merge(
        context,
        on=keys,
        how="left",
        validate="one_to_one"
    )

    speaker_match = (
        merged["speaker"].fillna("").astype(str)
        == merged["speaker_v54"].fillna("").astype(str)
    )

    message_match = (
        merged["message"].fillna("").astype(str)
        == merged["message_v54"].fillna("").astype(str)
    )

    matched = (
        merged["message_v54"].notna()
        & speaker_match
        & message_match
    )

    print(f"Successfully matched: {int(matched.sum())}")

    if not matched.all():

        raise ValueError(
            f"Only {int(matched.sum())}/{len(merged)} "
            "examples matched."
        )

    merged["previous_message"] = merged["previous_message_v54"]
    merged["next_message"] = merged["next_message_v54"]

    # STEP 4: Classify

    print("\n[5/6] Applying V5.5.4 classification...")

    predictions = merged.apply(
        classify_message,
        axis=1,
        result_type="expand"
    )

    predictions.columns = [
        "proposal_function_v5_5_4",
        "proposal_indicator_v5_5_4",
        "proposal_decision_reason_v5_5_4",
        "proposal_ambiguous_v5_5_4"
    ]

    merged = pd.concat(
        [merged, predictions],
        axis=1
    )

    merged["proposal_prediction_changed"] = (
        merged["proposal_indicator_v5_3"]
        != merged["proposal_indicator_v5_5_4"]
    )

    # STEP 5: Save outputs

    print("\n[6/6] Saving V5.5.4 outputs...")

    merged.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    function_distribution = (
        merged["proposal_function_v5_5_4"]
        .value_counts()
        .to_dict()
    )

    binary_distribution = (
        merged["proposal_indicator_v5_5_4"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    report = {

        "version": "V5.5.4",

        "pilot_examples": int(len(merged)),

        "matched_examples": int(matched.sum()),

        "function_distribution": {
            str(k): int(v)
            for k, v in function_distribution.items()
        },

        "binary_distribution": {
            str(k): int(v)
            for k, v in binary_distribution.items()
        },

        "changed_predictions_vs_v5_3": int(
            merged["proposal_prediction_changed"].sum()
        ),

        "ambiguous_examples": int(
            merged["proposal_ambiguous_v5_5_4"].sum()
        ),

        "note": (
            "Experimental rule-based pilot. "
            "Predictions have not been independently validated."
        )
    }

    OUTPUT_JSON.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    # FINAL REPORT

    print("\n" + "=" * 70)
    print("V5.5.4 PILOT COMPLETED")
    print("=" * 70)

    print("\nFUNCTION DISTRIBUTION:")

    print(
        merged["proposal_function_v5_5_4"]
        .value_counts()
        .to_string()
    )

    print("\nBINARY PROPOSAL DISTRIBUTION:")

    print(
        merged["proposal_indicator_v5_5_4"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print(
        "\nCHANGED PREDICTIONS VS V5.3:",
        report["changed_predictions_vs_v5_3"]
    )

    print(
        "AMBIGUOUS EXAMPLES:",
        report["ambiguous_examples"]
    )

    print("\nOUTPUT FILES:")
    print(OUTPUT_CSV)
    print(OUTPUT_JSON)

    print("\nV5.3, V5.4, V5.5.1, V5.5.2 and V5.5.3 remain unchanged.")

    print("NOTE: Experimental pilot; not human-validated.")


if __name__ == "__main__":
    main()
