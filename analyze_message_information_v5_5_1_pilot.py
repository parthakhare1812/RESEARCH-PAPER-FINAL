import json
import re
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
ANALYSIS_DIR = BASE_DIR / "Dialogue_Summarization" / "analysis"

V54_FILE = ANALYSIS_DIR / "message_information_features_v5_4.csv"
VALIDATION_FILE = ANALYSIS_DIR / "v5_3_independent_proposal_reannotation_completed.csv"

OUTPUT_CSV = ANALYSIS_DIR / "message_information_features_v5_5_1_pilot.csv"
OUTPUT_JSON = ANALYSIS_DIR / "message_information_analysis_v5_5_1_pilot.json"

KEY_COLUMNS = [
    "conversation_id",
    "message_position",
    "speaker",
    "message",
    "previous_message",
    "next_message",
    "proposal_indicator",
]

VALIDATION_COLUMNS = [
    "validation_id",
    "conversation_id",
    "message_position",
    "speaker",
    "message",
    "proposal_indicator",
    "sample_group",
    "manual_proposal_label",
    "review_notes",
]

# English patterns use word boundaries. Hindi patterns use explicit phrases:
# Python's \b is not dependable at all Devanagari boundaries.
ENGLISH_PROPOSAL_PATTERNS = [
    r"\blet'?s\b",
    r"\bshall we\b",
    r"\bhow about\b",
    r"\bwhy don'?t we\b",
    r"\bi suggest\b",
    r"\bi recommend\b",
    r"\bwe should\b",
    r"\bwe could\b",
    r"\bwould you like to\b",
    r"\bdo you want to\b",
    r"\bcome on\b",
    r"\blet us\b",
]

HINDI_PROPOSAL_PATTERNS = [
    r"क्या हम\s",                         # Avoid matching "क्या हमें"
    r"क्या तुम\s.*चलें",
    r"हमें\s+.*चाहिए",
    r"तुम्हें\s+.*चाहिए",
    r"क्यों न\s",
    r"क्यों नहीं\s.*(करें|चलें|जाएं|जाएँ)",
    r"चलो\s*(?:फिर\s*)?(?:कोई\s*)?(?:गेम|game|मूवी|movie|फिल्म|film)",
    r"चलो\s*(?:फिर\s*)?(?:एक बार\s*)?(?:खेलते हैं|देखते हैं|सोचते हैं|करते हैं|करें|करते|चलें|जाते हैं|मिलते हैं|पीते हैं|खाते हैं)",
    r"चलो\s*(?:फिर\s*)?(?:जल्दी\s*)?(?:शुरू करें|शुरू करते हैं|निकलें|निकलते हैं|बैठें|बैठते हैं)",
    r"चलो\s*(?:फिर\s*)?(?:order|ऑर्डर|मंगवा|payment|पेमेंट)",
    r"चलो\s*(?:फिर\s*)?(?:कॉफी|coffee|पिज़्ज़ा|pizza|बाहर|दुकान|शॉप|shop|library|लाइब्रेरी|outing|trip)",
    r"चलो\s*(?:फिर\s*)?(?:कल\s*)?मिलते हैं",
    r"चलो\s*(?:फिर\s*)?(?:मैं|हम)\s",
    r"चलो\s*(?:यार\s*)?(?:जल्दी\s*)?(?:तैयार हो जाओ|तैयार होते हैं)",
    r"चलो\s*(?:यार\s*)?(?:कुछ|कोई)\s+(?:अच्छा\s*)?(?:सोचते हैं|करते हैं|करें)",
    r"चलो\s*(?:यार\s*)?(?:library|लाइब्रेरी|मूवी|movie|कॉफी|coffee)\s+चलते हैं",
    r"चलो\s*(?:थोड़ा\s*)?(?:बाहर चलते हैं|काम पर focus करते हैं)",
    r"तुम बस चलो मेरे साथ",
    r"तैयार हो जाओ",
    r"जल्दी से\s*(?:खींच लेते हैं|शुरू करें|निकलते हैं)",
    r"मिलकर\s*(?:करें|पढ़ें|देखें|सोचें|प्लान करें)",
    r"एक बार\s*(?:करो|देखो|चलो|जाओ)",
    r"तुम\s+.*(?:करो|देखो|चलो|जाओ|ले लो)",
]

COMMITMENT_PATTERNS = [
    r"मैं\s+.*(?:करूँगा|करूंगा|करूँगी|करूंगी|जाऊँगा|जाऊंगा|देखूँगा|देखूंगा|बताऊँगा|बताऊंगा)",
    r"मैं\s+.*(?:करता हूँ|करती हूँ|देख लेता हूँ|देख लेती हूँ|बात करता हूँ|बात करती हूँ)",
    r"\bi will\b",
    r"\bi'll\b",
    r"\bi am going to\b",
    r"\bi promise\b",
    r"मैं कल\s",
]

ACCEPTANCE_START = [
    r"^(हाँ|हां|ठीक है|अच्छा ठीक है|ओके|okay|ok|sure|बिल्कुल|येस|yes|done|सही है)",
]

GOODWILL_PATTERNS = [
    r"\bbest of luck\b",
    r"\ball the best\b",
    r"\bgood luck\b",
    r"शुभकामनाएँ",
    r"शुभकामनाएं",
    r"best wishes",
]

TRANSITION_PATTERNS = [
    r"बाद में बात करते हैं",
    r"फिर बाद में",
    r"चलो फिर,?\s*(बाय|bye)",
    r"मिलते हैं फिर",
    r"see you",
    r"good night",
    r"goodbye",
    r"चलो फिर,?\s*best of luck",
]

NON_PROPOSAL_QUESTION_PATTERNS = [
    r"^क्या हमें\s",
    r"^चलो\s*(?:यार\s*)?(?:फिर\s*)?.*(?:कैसा है|कैसी है|कैसे हैं|कहाँ है|कितना है)\??$",
]

ACTION_CONTEXT_PATTERNS = [
    r"(खेलते हैं|देखने चले|देखते हैं|कर देते हैं|मंगवा लेते हैं|order कर देते हैं)",
    r"(कॉफी शॉप पर मिलते हैं|movie देखने चले|library चलते हैं)",
    r"(शाम को मिलते हैं|कल मिलते हैं|जल्दी से खींच लेते हैं)",
    r"(तैयार होते हैं|तैयार हो जाओ|निकलना है|निकलते हैं)",
    r"(कुछ सोचते हैं|मिलकर पढ़ते हैं|बाहर चलते हैं)",
]


def normalize(value):
    if pd.isna(value):
        return ""
    import unicodedata
    return unicodedata.normalize("NFC", str(value)).strip().lower()


def matches_any(text, patterns):
    return any(
        re.search(pattern, text, flags=re.IGNORECASE)
        for pattern in patterns
    )


def has_proposal_cue(text):
    return (
        matches_any(text, ENGLISH_PROPOSAL_PATTERNS)
        or matches_any(text, HINDI_PROPOSAL_PATTERNS)
    )


def is_acceptance(text, previous):
    starts_with_acceptance = matches_any(text, ACCEPTANCE_START)
    previous_has_proposal = has_proposal_cue(previous)

    if starts_with_acceptance and previous_has_proposal:
        return True

    if re.search(
        r"^(चलो|chalo)\s*(ठीक है|ठीक|okay|ok|हाँ|हां)",
        text,
        flags=re.IGNORECASE,
    ):
        return True

    return False


def is_commitment(text):
    return matches_any(text, COMMITMENT_PATTERNS)


def is_goodwill_or_transition(text):
    return (
        matches_any(text, GOODWILL_PATTERNS)
        or matches_any(text, TRANSITION_PATTERNS)
    )


def is_non_proposal_question(text):
    return matches_any(text, NON_PROPOSAL_QUESTION_PATTERNS)


def has_action_context(text):
    return matches_any(text, ACTION_CONTEXT_PATTERNS)


def classify_message(row):
    current = normalize(row["message"])
    previous = normalize(row["previous_message"])
    next_message = normalize(row["next_message"])

    if not current:
        return {
            "proposal_indicator_v5_5_1": 0,
            "proposal_function_v5_5_1": "Other",
            "proposal_decision_reason_v5_5_1": "empty_message",
            "proposal_ambiguous_v5_5_1": 1,
        }

    # Greetings, goodwill and explicit closings are not proposals.
    if is_goodwill_or_transition(current):
        return {
            "proposal_indicator_v5_5_1": 0,
            "proposal_function_v5_5_1": "Conversational Transition",
            "proposal_decision_reason_v5_5_1": "goodwill_or_transition",
            "proposal_ambiguous_v5_5_1": 0,
        }

    # Personal future commitments are separated from invitations/proposals.
    if is_commitment(current) and not re.search(
        r"(चलो|आओ|क्या हम|let's|shall we)",
        current,
        flags=re.IGNORECASE,
    ):
        return {
            "proposal_indicator_v5_5_1": 0,
            "proposal_function_v5_5_1": "Commitment",
            "proposal_decision_reason_v5_5_1": "first_person_commitment",
            "proposal_ambiguous_v5_5_1": 0,
        }

    # A question asking for information should not become a proposal merely
    # because it contains a similar-looking Hindi phrase.
    if is_non_proposal_question(current):
        return {
            "proposal_indicator_v5_5_1": 0,
            "proposal_function_v5_5_1": "Other",
            "proposal_decision_reason_v5_5_1": "information_seeking_question",
            "proposal_ambiguous_v5_5_1": 0,
        }

    if is_acceptance(current, previous):
        return {
            "proposal_indicator_v5_5_1": 0,
            "proposal_function_v5_5_1": "Acceptance",
            "proposal_decision_reason_v5_5_1": "acceptance_in_context",
            "proposal_ambiguous_v5_5_1": 0,
        }

    if has_proposal_cue(current) or has_action_context(current):
        return {
            "proposal_indicator_v5_5_1": 1,
            "proposal_function_v5_5_1": "Proposal",
            "proposal_decision_reason_v5_5_1": (
                "explicit_hindi_or_english_proposal_pattern"
                if has_proposal_cue(current)
                else "action_oriented_hindi_construction"
            ),
            "proposal_ambiguous_v5_5_1": 0,
        }

    # Next-message agreement is supporting context only. It is used for
    # weak "चलो" invitations, never as a stand-alone proof of a proposal.
    next_message_agrees = bool(
        re.search(
            r"^(हाँ|हां|ठीक है|ओके|okay|ok|बिल्कुल|yes|sure)",
            next_message,
            flags=re.IGNORECASE,
        )
    )
    current_has_invitation_verb = bool(
        re.search(
            r"(चलो|चल|chalo).*(चलें|जाएं|जाएँ|मिलते हैं|देखें|करें)",
            current,
            flags=re.IGNORECASE,
        )
    )

    if next_message_agrees and current_has_invitation_verb:
        return {
            "proposal_indicator_v5_5_1": 1,
            "proposal_function_v5_5_1": "Proposal",
            "proposal_decision_reason_v5_5_1": "proposal_supported_by_next_response",
            "proposal_ambiguous_v5_5_1": 0,
        }

    if re.search(r"(चलो|chalo|चल)", current, flags=re.IGNORECASE):
        return {
            "proposal_indicator_v5_5_1": 0,
            "proposal_function_v5_5_1": "Other",
            "proposal_decision_reason_v5_5_1": "weak_cue_without_clear_action",
            "proposal_ambiguous_v5_5_1": 1,
        }

    return {
        "proposal_indicator_v5_5_1": 0,
        "proposal_function_v5_5_1": "Other",
        "proposal_decision_reason_v5_5_1": "no_proposal_function_detected",
        "proposal_ambiguous_v5_5_1": 0,
    }


def main():
    print("=" * 70)
    print("V5.5.1 CONTEXT-AWARE PROPOSAL DETECTION - PILOT")
    print("=" * 70)

    if not V54_FILE.exists():
        raise FileNotFoundError(f"V5.4 input not found: {V54_FILE}")

    if not VALIDATION_FILE.exists():
        raise FileNotFoundError(
            f"Validation file not found: {VALIDATION_FILE}"
        )

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n[1/5] Loading validation examples...")

    validation = pd.read_csv(
        VALIDATION_FILE,
        encoding="utf-8-sig",
        dtype={"conversation_id": "string"},
    )

    missing_validation_columns = [
        column for column in VALIDATION_COLUMNS
        if column not in validation.columns
    ]

    if missing_validation_columns:
        raise ValueError(
            f"Validation columns missing: {missing_validation_columns}"
        )

    if validation["validation_id"].duplicated().any():
        raise ValueError("Duplicate validation_id values found.")

    if validation.duplicated(
        subset=["conversation_id", "message_position"]
    ).any():
        raise ValueError("Duplicate validation message keys found.")

    print("Validation examples:", len(validation))

    print("\n[2/5] Loading V5.4 context fields...")

    v54 = pd.read_csv(
        V54_FILE,
        usecols=KEY_COLUMNS,
        encoding="utf-8-sig",
        dtype={"conversation_id": "string"},
    )

    if v54.duplicated(
        subset=["conversation_id", "message_position"]
    ).any():
        raise ValueError("Duplicate V5.4 message keys found.")

    print("V5.4 messages loaded:", len(v54))

    print("\n[3/5] Matching validation examples...")

    context_columns = [
        "conversation_id",
        "message_position",
        "speaker",
        "message",
        "previous_message",
        "next_message",
    ]

    matched = validation.merge(
        v54[context_columns],
        on=["conversation_id", "message_position"],
        how="left",
        suffixes=("_validation", "_v54"),
        validate="one_to_one",
        indicator=True,
    )

    unmatched = matched[matched["_merge"] != "both"]

    if len(unmatched):
        raise ValueError(
            f"{len(unmatched)} validation examples could not be matched. "
            "No output was written."
        )

    mismatched_speakers = matched[
        matched["speaker_validation"].astype(str)
        != matched["speaker_v54"].astype(str)
    ]

    if len(mismatched_speakers):
        raise ValueError(
            f"{len(mismatched_speakers)} speaker mismatches found."
        )

    mismatched_messages = matched[
        matched["message_validation"].astype(str)
        != matched["message_v54"].astype(str)
    ]

    if len(mismatched_messages):
        raise ValueError(
            f"{len(mismatched_messages)} message mismatches found."
        )

    matched["speaker"] = matched["speaker_v54"]
    matched["message"] = matched["message_v54"]

    matched = matched.drop(
        columns=[
            "_merge",
            "speaker_validation",
            "speaker_v54",
            "message_validation",
            "message_v54",
        ]
    )

    print("Successfully matched:", len(matched))
    print("Message and speaker consistency verified.")

    print("\n[4/5] Applying V5.5 classification...")

    predictions = matched.apply(
        classify_message,
        axis=1,
        result_type="expand",
    )

    result = pd.concat([matched, predictions], axis=1)

    result = result.rename(
        columns={
            "proposal_indicator": "proposal_indicator_v5_3",
        }
    )

    result["proposal_prediction_changed"] = (
        result["proposal_indicator_v5_3"]
        != result["proposal_indicator_v5_5_1"]
    ).astype(int)

    result.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n[5/5] Generating pilot report...")

    function_counts = result["proposal_function_v5_5_1"].value_counts().to_dict()
    binary_counts = result["proposal_indicator_v5_5_1"].value_counts().to_dict()
    reason_counts = (
        result["proposal_decision_reason_v5_5_1"].value_counts().to_dict()
    )

    report = {
        "experiment": "V5.5.1 Context-Aware Proposal Detection Pilot",
        "input_v54": str(V54_FILE),
        "validation_input": str(VALIDATION_FILE),
        "output_csv": str(OUTPUT_CSV),
        "validation_examples": int(len(result)),
        "matched_examples": int(len(result)),
        "v5_3_proposal_count": int(
            result["proposal_indicator_v5_3"].sum()
        ),
        "v5_5_proposal_count": int(
            result["proposal_indicator_v5_5_1"].sum()
        ),
        "v5_5_binary_distribution": {
            str(key): int(value) for key, value in binary_counts.items()
        },
        "v5_5_function_distribution": {
            str(key): int(value) for key, value in function_counts.items()
        },
        "decision_reason_distribution": {
            str(key): int(value) for key, value in reason_counts.items()
        },
        "changed_predictions": int(
            result["proposal_prediction_changed"].sum()
        ),
        "ambiguous_examples": int(
            result["proposal_ambiguous_v5_5_1"].sum()
        ),
        "manual_labels_completed": int(
            result["manual_proposal_label"].notna().sum()
        ),
        "evaluation_status": (
            "Not evaluated: independent manual annotation is incomplete."
        ),
        "method": (
            "Experimental rule-based classification using current, "
            "previous and next messages and speaker information."
        ),
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=4)

    print("\n" + "=" * 70)
    print("V5.5.1 PILOT COMPLETED")
    print("=" * 70)

    print("\nFUNCTION DISTRIBUTION:")
    print(result["proposal_function_v5_5_1"].value_counts().to_string())

    print("\nBINARY PROPOSAL DISTRIBUTION:")
    print(result["proposal_indicator_v5_5_1"].value_counts().to_string())

    print("\nCHANGED PREDICTIONS:", report["changed_predictions"])
    print("AMBIGUOUS EXAMPLES:", report["ambiguous_examples"])

    print("\nOUTPUT FILES:")
    print(OUTPUT_CSV.resolve())
    print(OUTPUT_JSON.resolve())

    print("\nIMPORTANT:")
    print("These are pilot predictions, not human-validated results.")
    print("V5.3 and V5.4 source files were not modified.")


if __name__ == "__main__":
    main()
