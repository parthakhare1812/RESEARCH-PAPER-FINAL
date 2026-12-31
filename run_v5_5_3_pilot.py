
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "Dialogue_Summarization" / "analysis"

VALIDATION_PATH = (
    ANALYSIS /
    "v5_3_independent_proposal_reannotation_completed.csv"
)

V54_PATH = (
    ANALYSIS /
    "message_information_features_v5_4.csv"
)

V551_PATH = (
    ANALYSIS /
    "message_information_features_v5_5_1_pilot.csv"
)

OUTPUT_CSV = (
    ANALYSIS /
    "message_information_features_v5_5_3_pilot.csv"
)

OUTPUT_JSON = (
    ANALYSIS /
    "message_information_analysis_v5_5_3_pilot.json"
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
]


PROPOSAL_PATTERNS = [

    # Explicit Hindi suggestions
    r"क्या\s+हम\s+.{1,100}\s+चलें\??",
    r"क्या\s+हम\s+.{1,100}\s+करें\??",
    r"क्या\s+हम\s+.{1,100}\s+जाएं\??",
    r"क्या\s+हम\s+.{1,100}\s+जाएँ\??",

    # Hindi action suggestions
    r"चलो\s*(?:अब\s*)?शुरू करें",
    r"चलो\s*(?:कोई\s*)?और तरीका निकालते हैं",
    r"चलो\s*(?:फिर\s*)?(?:bookings|booking|बुकिंग)",
    r"चलो\s*(?:कोई बात नहीं,\s*)?(?:कॉफी|coffee)\s+पीते हैं",
    r"चलो\s+मथुरा",
    r"चलो\s*(?:फिर\s*)?(?:कल\s*)?movie देखने चलते हैं",
    r"चलो\s+कोई गेम",
    r"चलो\s+.*(?:खेलते हैं|देखते हैं|सोचते हैं|करते हैं|करें|चलें|जाते हैं|मिलते हैं|पीते हैं|खाते हैं)",

    # Ordering and purchasing suggestions
    r"चलो\s*(?:फिर\s*)?(?:कुछ\s*)?मंगवा लेते हैं",
    r"चलो\s*(?:फिर\s*)?order कर देते हैं",
    r"चलो\s*(?:फिर\s*)?ऑर्डर कर देते हैं",
    r"चलो\s*(?:फिर\s*)?ऑर्डर करते हैं",
    r"चलो\s*(?:फिर\s*)?order करते हैं",

    # Mixed Hindi-English action suggestions
    r"चलो\s*,?\s*let'?s\s+go",
    r"चलो\s+.*(?:library|शॉप|shop|मथुरा|movie|पिज़्ज़ा)",
    r"चलो\s+भाई,\s*मिलते हैं स्टेशन पर",
    r"चलो\s+फिर\s+कल",

    # Direct invitations and action instructions
    r"तुम\s+बस\s+चलो\s+मेरे\s+साथ",
    r"तुम\s+मेरे\s+साथ\s+चलो",
    r"मेरे\s+साथ\s+चलो",

    # Other action patterns
    r"चलो\s+कुछ करना पड़ेगा",
    r"चलो\s+यार,\s*समय बर्बाद ना करें",
    r"चलो\s+यार,\s*थोड़ा और इंतजार कर",
    r"चलो\s+.*(?:कर लेते हैं|कर दें|करते हैं)",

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
# MESSAGE CLASSIFICATION
# ============================================================

def classify_message(row):

    message = normalize(row.get("message", ""))
    previous = normalize(row.get("previous_message", ""))
    following = normalize(row.get("next_message", ""))

    # --------------------------------------------------------
    # 1. Information-seeking questions
    # --------------------------------------------------------

    if matches(message, INFORMATION_QUESTION_PATTERNS):

        if "?" in message or "कैसा है" in message:

            return (
                "Other",
                0,
                "information_seeking_question",
                0
            )

    # --------------------------------------------------------
    # 2. Conversational transitions
    # --------------------------------------------------------

    if matches(message, TRANSITION_PATTERNS):

        return (
            "Conversational Transition",
            0,
            "goodwill_or_transition",
            0
        )

    # --------------------------------------------------------
    # 3. Acceptance of previous proposal
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # 4. First-person commitments
    # --------------------------------------------------------

    if matches(message, COMMITMENT_PATTERNS):

        if not matches(
            message,
            [
                r"चलो\s*(?:यार,\s*)?(?:मैं|हम)\s+"
            ]
        ):

            return (
                "Commitment",
                0,
                "first_person_commitment",
                0
            )

    # --------------------------------------------------------
    # 5. Explicit proposals and invitations
    # --------------------------------------------------------

    if matches(message, PROPOSAL_PATTERNS):

        return (
            "Proposal",
            1,
            "explicit_action_or_invitation",
            0
        )

    # --------------------------------------------------------
    # 6. Contextual proposal supported by next message
    # --------------------------------------------------------

    next_message_accepts = matches(
        following,
        NEXT_ACCEPTANCE_PATTERNS
    )

    if (
        matches(message, WEAK_CUE_PATTERNS)
        and next_message_accepts
        and not matches(
            message,
            [
                r"best of luck",
                r"कैसा है",
                r"बाद में बात करते हैं",
            ]
        )
    ):

        return (
            "Proposal",
            1,
            "weak_invitation_supported_by_next_message",
            0
        )

    # --------------------------------------------------------
    # 7. Weak proposal cue
    # --------------------------------------------------------

    if matches(message, WEAK_CUE_PATTERNS):

        return (
            "Other",
            0,
            "weak_cue_without_clear_action",
            1
        )

    # --------------------------------------------------------
    # 8. Other
    # --------------------------------------------------------

    return (
        "Other",
        0,
        "no_proposal_function_detected",
        0
    )


# ============================================================
# LOAD ORIGINAL V5.3 BASELINE
# ============================================================

def load_baseline(validation):

    print("\n[2/6] Recovering V5.3 baseline from V5.5.1...")

    if not V551_PATH.exists():

        raise FileNotFoundError(
            f"V5.5.1 baseline file not found: {V551_PATH}"
        )

    baseline = pd.read_csv(
        V551_PATH,
        encoding="utf-8-sig",
        usecols=[
            "validation_id",
            "proposal_indicator_v5_3"
        ]
    )

    if baseline["validation_id"].duplicated().any():

        raise ValueError(
            "Duplicate validation IDs found in V5.5.1."
        )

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

        raise ValueError(
            "Some V5.3 baseline predictions are missing."
        )

    print("V5.3 baseline recovered successfully.")

    return validation


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("=" * 70)
    print("V5.5.3 IMPROVED HINGLISH PROPOSAL DETECTION - PILOT")
    print("=" * 70)

    # --------------------------------------------------------
    # STEP 1: Validation data
    # --------------------------------------------------------

    print("\n[1/6] Loading validation examples...")

    if not VALIDATION_PATH.exists():

        raise FileNotFoundError(
            f"Validation file not found: {VALIDATION_PATH}"
        )

    validation = pd.read_csv(
        VALIDATION_PATH,
        encoding="utf-8-sig"
    )

    print(f"Validation examples: {len(validation)}")

    if "validation_id" not in validation.columns:

        raise ValueError(
            "validation_id column missing from validation file."
        )

    validation = load_baseline(validation)

    # --------------------------------------------------------
    # STEP 3: V5.4 context
    # --------------------------------------------------------

    print("\n[3/6] Loading V5.4 message context...")

    if not V54_PATH.exists():

        raise FileNotFoundError(
            f"V5.4 file not found: {V54_PATH}"
        )

    v54 = pd.read_csv(
        V54_PATH,
        encoding="utf-8-sig"
    )

    print(f"V5.4 messages loaded: {len(v54)}")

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

        raise ValueError(
            f"Missing V5.4 columns: {missing}"
        )

    if v54.duplicated(keys).any():

        raise ValueError(
            "Duplicate conversation/message-position keys found."
        )

    context = v54[required].rename(
        columns={
            "speaker": "speaker_v54",
            "message": "message_v54",
            "previous_message": "previous_message_v54",
            "next_message": "next_message_v54"
        }
    )

    # --------------------------------------------------------
    # STEP 4: Match examples
    # --------------------------------------------------------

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
            "examples matched consistently."
        )

    merged["previous_message"] = merged["previous_message_v54"]
    merged["next_message"] = merged["next_message_v54"]

    # --------------------------------------------------------
    # STEP 5: Classification
    # --------------------------------------------------------

    print("\n[5/6] Applying V5.5.3 classification...")

    predictions = merged.apply(
        classify_message,
        axis=1,
        result_type="expand"
    )

    predictions.columns = [
        "proposal_function_v5_5_3",
        "proposal_indicator_v5_5_3",
        "proposal_decision_reason_v5_5_3",
        "proposal_ambiguous_v5_5_3"
    ]

    merged = pd.concat(
        [merged, predictions],
        axis=1
    )

    merged["proposal_prediction_changed"] = (
        merged["proposal_indicator_v5_3"]
        != merged["proposal_indicator_v5_5_3"]
    )

    # --------------------------------------------------------
    # STEP 6: Save results
    # --------------------------------------------------------

    print("\n[6/6] Saving pilot outputs...")

    merged.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    function_distribution = (
        merged["proposal_function_v5_5_3"]
        .value_counts()
        .to_dict()
    )

    binary_distribution = (
        merged["proposal_indicator_v5_5_3"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    report = {

        "version": "V5.5.3",

        "pilot_examples": int(len(merged)),

        "matched_examples": int(matched.sum()),

        "function_distribution": {
            str(key): int(value)
            for key, value in function_distribution.items()
        },

        "binary_distribution": {
            str(key): int(value)
            for key, value in binary_distribution.items()
        },

        "changed_predictions_vs_v5_3": int(
            merged["proposal_prediction_changed"].sum()
        ),

        "ambiguous_examples": int(
            merged["proposal_ambiguous_v5_5_3"].sum()
        ),

        "note": (
            "Experimental rule-based pilot. "
            "Predictions are not human-validated."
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

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("V5.5.3 PILOT COMPLETED")
    print("=" * 70)

    print("\nFUNCTION DISTRIBUTION:")

    print(
        merged["proposal_function_v5_5_3"]
        .value_counts()
        .to_string()
    )

    print("\nBINARY PROPOSAL DISTRIBUTION:")

    print(
        merged["proposal_indicator_v5_5_3"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print(
        "\nCHANGED PREDICTIONS VS V5.3: "
        f"{report['changed_predictions_vs_v5_3']}"
    )

    print(
        "AMBIGUOUS EXAMPLES: "
        f"{report['ambiguous_examples']}"
    )

    print("\nOUTPUT FILES:")
    print(OUTPUT_CSV)
    print(OUTPUT_JSON)

    print("\nIMPORTANT:")
    print("These are experimental pilot predictions.")
    print("They are not human-validated results.")
    print("V5.3, V5.4, V5.5.1 and V5.5.2 remain unchanged.")


if __name__ == "__main__":
    main()
