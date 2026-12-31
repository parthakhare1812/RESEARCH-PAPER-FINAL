
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "Dialogue_Summarization" / "analysis"

V54_PATH = ANALYSIS / "message_information_features_v5_4.csv"

VALIDATION_PATH = (
    ANALYSIS /
    "v5_3_independent_proposal_reannotation_completed.csv"
)

V551_PATH = (
    ANALYSIS /
    "message_information_features_v5_5_1_pilot.csv"
)

OUTPUT_CSV = (
    ANALYSIS /
    "message_information_features_v5_5_2_pilot.csv"
)

OUTPUT_JSON = (
    ANALYSIS /
    "message_information_analysis_v5_5_2_pilot.json"
)


def normalize(value):

    if pd.isna(value):
        return ""

    value = unicodedata.normalize("NFC", str(value))
    value = value.lower()
    value = re.sub(r"\s+", " ", value).strip()

    return value


def matches(text, patterns):

    return any(
        re.search(pattern, text, flags=re.IGNORECASE)
        for pattern in patterns
    )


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


QUESTION_ONLY_PATTERNS = [
    r"^क्या हमें\s",
    r"^चलो यार[, ]+तेरा फोन कैसा है",
]


COMMITMENT_PATTERNS = [
    r"\bमैं\s+(?:कल\s+)?(?:बात|मिल|ढूंढ|देख|कर|पता)\w*",
    r"मैं\s*(?:कल\s*)?(?:उनसे|चाचा जी से).{0,35}(?:बात|मिलकर|पता)",
    r"मैं तुम्हारी राह देख रहा हूँ",
]


ACCEPTANCE_PATTERNS = [
    r"^(?:हाँ|हां|okay|ok|ठीक है|बिल्कुल|whatever)",
    r"तुम कहो तो चलते हैं",
    r"तुम्हारी बात सही है",
    r"मैं भी देखना चाहता हूँ",
    r"चलते हैं तुम्हारे",
    r"चलो वह दूसरी शॉप में",
]


PROPOSAL_PATTERNS = [
    r"चलो\s*(?:अब\s*)?शुरू करें",
    r"चलो\s*(?:कोई\s*)?और तरीका निकालते हैं",
    r"चलो\s*(?:फिर\s*)?(?:bookings|booking|बुकिंग)",
    r"चलो\s*(?:कोई बात नहीं,\s*)?(?:कॉफी|coffee)\s+पीते हैं",
    r"चलो\s+मथुरा",
    r"चलो\s*(?:फिर\s*)?(?:कल\s*)?movie देखने चलते हैं",
    r"चलो\s*(?:फिर\s*)?(?:मैं|हम)\s+ढूंढता",
    r"चलो\s*(?:फिर\s*)?(?:मैं|हम)\s+कुछ",
    r"चलो\s*(?:यार,\s*)?(?:समय बर्बाद ना करें|थोड़ा और इंतजार कर)",
    r"चलो\s+कुछ करना पड़ेगा",
    r"चलो\s+मिलते हैं",
    r"चलो\s+गे",
    r"चलो\s+कोई गेम",
    r"चलो\s+.*(?:खेलते हैं|देखते हैं|सोचते हैं|करते हैं|करें|चलें|जाते हैं|मिलते हैं|पीते हैं|खाते हैं)",
    r"(?:कॉफी|coffee)\s+पीते हैं\s+शाम को",
    r"चलो\s+.*(?:library|शॉप|shop|मथुरा|movie|पिज़्ज़ा)",
    r"चलो\s+भाई,\s*मिलते हैं स्टेशन पर",
    r"चलो\s+फिर\s+कल",
    r"चलो\s+यार,\s*थोड़ा और इंतजार कर",
    r"चलो\s+फिर,\s*bookings करनी हैं",
    r"चलो\s+अब\s+शुरू करें",
    r"चलो\s+कोई और तरीका निकालते हैं",
    r"चलो\s+मथुरा\?",
    r"चलो\s+यार,\s*समय बर्बाद ना करें",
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
]


def classify_message(row):

    message = normalize(row.get("message", ""))
    previous = normalize(row.get("previous_message", ""))
    following = normalize(row.get("next_message", ""))

    # 1. Information-seeking questions

    if matches(message, QUESTION_ONLY_PATTERNS):

        if "?" in message or "कैसा है" in message:

            return (
                "Other",
                0,
                "information_seeking_question",
                0
            )

    # 2. Conversational transitions and goodwill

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

    # 4. Personal commitment

    if matches(message, COMMITMENT_PATTERNS):

        if not matches(
            message,
            [r"चलो\s*(?:यार,\s*)?(?:मैं|हम)\s+"]
        ):

            return (
                "Commitment",
                0,
                "first_person_commitment",
                0
            )

    # 5. Explicit proposals and action suggestions

    if matches(message, PROPOSAL_PATTERNS):

        return (
            "Proposal",
            1,
            "explicit_action_or_invitation",
            0
        )

    # 6. Contextual proposal supported by the next message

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

    # 7. Weak or unclear proposal cues

    if matches(message, WEAK_CUE_PATTERNS):

        return (
            "Other",
            0,
            "weak_cue_without_clear_action",
            1
        )

    return (
        "Other",
        0,
        "no_proposal_function_detected",
        0
    )


def load_baseline(validation):

    print("\nLoading V5.3 baseline predictions...")

    if not V551_PATH.exists():

        raise FileNotFoundError(
            "V5.5.1 pilot output is required to recover "
            f"the original V5.3 predictions:\n{V551_PATH}"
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
            "Duplicate validation IDs found in V5.5.1 baseline."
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

        missing = validation.loc[
            validation["proposal_indicator_v5_3"].isna(),
            "validation_id"
        ].tolist()

        raise ValueError(
            "Could not recover V5.3 baseline for validation IDs: "
            f"{missing}"
        )

    print("Baseline source: V5.5.1 pilot output")
    print("V5.3 baseline predictions recovered successfully.")

    return validation


def main():

    print("=" * 70)
    print("V5.5.2 CONTEXT-AWARE PROPOSAL DETECTION - PILOT")
    print("=" * 70)

    # --------------------------------------------------
    # STEP 1: Load validation examples
    # --------------------------------------------------

    print("\n[1/5] Loading validation examples...")

    if not VALIDATION_PATH.exists():

        raise FileNotFoundError(
            f"Validation file not found: {VALIDATION_PATH}"
        )

    validation = pd.read_csv(
        VALIDATION_PATH,
        encoding="utf-8-sig"
    )

    print(f"Validation examples: {len(validation)}")

    validation = load_baseline(validation)

    # --------------------------------------------------
    # STEP 2: Load V5.4 context fields
    # --------------------------------------------------

    print("\n[2/5] Loading V5.4 context fields...")

    if not V54_PATH.exists():

        raise FileNotFoundError(
            f"V5.4 file not found: {V54_PATH}"
        )

    v54 = pd.read_csv(
        V54_PATH,
        encoding="utf-8-sig"
    )

    print(f"V5.4 messages loaded: {len(v54)}")

    # --------------------------------------------------
    # STEP 3: Match validation examples
    # --------------------------------------------------

    print("\n[3/5] Matching validation examples...")

    keys = [
        "conversation_id",
        "message_position"
    ]

    required_columns = keys + [
        "speaker",
        "message",
        "previous_message",
        "next_message"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in v54.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing V5.4 columns: {missing_columns}"
        )

    if v54.duplicated(keys).any():

        raise ValueError(
            "Duplicate conversation/message-position keys "
            "found in V5.4."
        )

    context = v54[required_columns].copy()

    merged = validation.merge(
        context,
        on=keys,
        how="left",
        suffixes=("_validation", "_v54"),
        validate="one_to_one"
    )

    bad_speaker = (
        merged["speaker_validation"].fillna("").astype(str)
        != merged["speaker_v54"].fillna("").astype(str)
    )

    bad_message = (
        merged["message_validation"].fillna("").astype(str)
        != merged["message_v54"].fillna("").astype(str)
    )

    matched = (
        merged["message_v54"].notna()
        & ~bad_speaker
        & ~bad_message
    )

    print(f"Successfully matched: {int(matched.sum())}")

    if not matched.all():

        raise ValueError(
            f"Only {int(matched.sum())}/{len(merged)} "
            "validation examples matched consistently."
        )

    merged["speaker"] = merged["speaker_v54"]
    merged["message"] = merged["message_v54"]
    merged["previous_message"] = merged["previous_message_v54"]
    merged["next_message"] = merged["next_message_v54"]

    # --------------------------------------------------
    # STEP 4: Apply V5.5.2 classification
    # --------------------------------------------------

    print("\n[4/5] Applying V5.5.2 classification...")

    predictions = merged.apply(
        classify_message,
        axis=1,
        result_type="expand"
    )

    predictions.columns = [
        "proposal_function_v5_5_2",
        "proposal_indicator_v5_5_2",
        "proposal_decision_reason_v5_5_2",
        "proposal_ambiguous_v5_5_2"
    ]

    merged = pd.concat(
        [merged, predictions],
        axis=1
    )

    merged["proposal_prediction_changed"] = (
        merged["proposal_indicator_v5_3"]
        != merged["proposal_indicator_v5_5_2"]
    )

    # --------------------------------------------------
    # STEP 5: Save pilot outputs
    # --------------------------------------------------

    print("\n[5/5] Generating pilot report...")

    merged.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    function_distribution = (
        merged["proposal_function_v5_5_2"]
        .value_counts()
        .to_dict()
    )

    binary_distribution = (
        merged["proposal_indicator_v5_5_2"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    report = {
        "version": "V5.5.2",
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
            merged["proposal_ambiguous_v5_5_2"].sum()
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

    # --------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("V5.5.2 PILOT COMPLETED")
    print("=" * 70)

    print("\nFUNCTION DISTRIBUTION:")

    print(
        merged["proposal_function_v5_5_2"]
        .value_counts()
        .to_string()
    )

    print("\nBINARY PROPOSAL DISTRIBUTION:")

    print(
        merged["proposal_indicator_v5_5_2"]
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
    print("These are pilot predictions, not human-validated results.")
    print("V5.3 and V5.4 source files were not modified.")


if __name__ == "__main__":
    main()
