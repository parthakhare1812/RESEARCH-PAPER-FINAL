
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "Dialogue_Summarization" / "analysis"

INPUT_FILE = ANALYSIS / "v5_5_7_independent_validation_sample_300.csv"
V54_FILE = ANALYSIS / "message_information_features_v5_4.csv"

OUTPUT_CSV = ANALYSIS / "v5_5_8_1_independent_validation_predictions_300.csv"
OUTPUT_JSON = ANALYSIS / "v5_5_8_1_independent_validation_predictions_300.json"

COMPARISON_CSV = ANALYSIS / "v5_5_8_1_v5_5_7_diagnostic_comparison_300.csv"


# ============================================================
# NORMALIZATION AND PATTERN MATCHING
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


def to_bool(value):
    if isinstance(value, bool):
        return value

    if pd.isna(value):
        return False

    return str(value).strip().lower() in {"true", "1", "yes"}


# ============================================================
# V5.5.5 BASE CLASSIFICATION PATTERNS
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
    r"समय बर्बाद ना करें",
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
    r"बेस्ट आइडिया है",
    r"यह तो बेस्ट आइडिया",
    r"अच्छा आइडिया है",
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
    r"मैं.*साफ़?\s*कर\s*दूंगा",
    r"मैं.*साफ़?\s*कर\s*दूँगा",
    r"मैं.*कर\s*दूंगा",
    r"मैं.*कर\s*दूँगा",
]

PROPOSAL_PATTERNS = [
    r"क्या\s+हम\s+.{1,100}\s+चलें\??",
    r"क्या\s+हम\s+.{1,100}\s+करें\??",
    r"क्या\s+हम\s+.{1,100}\s+जाएं\??",
    r"क्या\s+हम\s+.{1,100}\s+जाएँ\??",

    r"पिज्ज़ा अच्छा है ना",
    r"पिज़्ज़ा अच्छा है ना",
    r"पिज्जा अच्छा है ना",
    r"पिज़्ज़ा.*अच्छा है",
    r"तो क्या हुआ.*अच्छा है",

    r"शेयर\s+करोगे",
    r"शेयर\s+करोगी",
    r"मिलवा\s+(?:दे|दो|जल्दी)",
    r"मिलवा\s+अपनी",
    r"जल्दी\s+मिलवा",
    r"मेरे\s+साथ\s+चलो",
    r"तुम\s+बस\s+चलो\s+मेरे\s+साथ",
    r"तुम\s+मेरे\s+साथ\s+चलो",

    r"\btry\s+कर",
    r"\btry\s+करो",
    r"\btry\s+करना",
    r"कोशिश\s+कर",
    r"कोशिश\s+करो",
    r"एक बार\s+.*(?:कर|देख|जाओ)",

    r"चलो\s*(?:अब\s*)?शुरू करें",
    r"चलो\s*(?:कोई\s*)?और तरीका निकालते हैं",
    r"चलो\s*(?:फिर\s*)?[, ]*(?:bookings|booking|बुकिंग)",
    r"चलो\s*(?:कोई बात नहीं,\s*)?(?:कॉफी|coffee)\s+पीते हैं",
    r"चलो\s+मथुरा",

    r"चलो\s*(?:फिर\s*)?[, ]*(?:कल\s*)?movie देखने चलते हैं",
    r"चलो\s+कोई गेम",
    r"चलो\s+.*(?:खेलते हैं|देखते हैं|सोचते हैं|करते हैं|करें|चलें|जाते हैं|मिलते हैं|पीते हैं|खाते हैं)",

    r"चलो\s*(?:फिर\s*)?[, ]*मंगवा\s+लेते हैं",
    r"चलो\s*(?:फिर\s*)?[, ]*order\s+कर\s+देते हैं",
    r"चलो\s*(?:फिर\s*)?[, ]*ऑर्डर\s+कर\s+देते हैं",
    r"चलो\s*(?:फिर\s*)?[, ]*ऑर्डर\s+करते हैं",
    r"चलो\s*(?:फिर\s*)?[, ]*order\s+करते हैं",

    r"चलो\s*(?:फिर\s*)?[, ]+.*(?:कर लेते हैं|कर दें|करते हैं)",

    r"चलो\s*,?\s*let'?s\s+go",
    r"चलो\s+.*(?:library|शॉप|shop|मथुरा|movie|पिज़्ज़ा)",
    r"चलो\s+भाई,\s*मिलते हैं स्टेशन पर",
    r"चलो\s+फिर\s+कल",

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

PREVIOUS_PROPOSAL_CUES = [
    r"चलो",
    r"चलते हैं",
    r"चलें",
    r"जाते हैं",
    r"जाएं",
    r"जाएँ",
    r"क्या हम",
    r"देखने चलते हैं",
    r"कॉफी पीते हैं",
    r"movie",
    r"मूवी",
    r"पिज़्ज़ा",
    r"मथुरा",
    r"शॉप",
    r"shop",
    r"मिलते हैं",
    r"करें",
    r"करते हैं",
]


def previous_message_has_proposal(previous):
    return matches(previous, PREVIOUS_PROPOSAL_CUES)


# ============================================================
# V5.5.5 CLASSIFIER
# ============================================================

def classify_v5_5_5(row):

    message = normalize(row["message"])
    previous = normalize(row["previous_message"])
    following = normalize(row["next_message"])

    previous_has_proposal = previous_message_has_proposal(previous)

    if matches(message, INFORMATION_QUESTION_PATTERNS):
        return "Other", 0, "information_seeking_question", False

    if matches(message, TRANSITION_PATTERNS):
        return (
            "Conversational Transition",
            0,
            "conversational_transition_without_specific_action",
            False
        )

    if previous_has_proposal and matches(message, ACCEPTANCE_PATTERNS):
        return "Acceptance", 0, "acceptance_of_previous_proposal", False

    if matches(message, COMMITMENT_PATTERNS):
        return "Commitment", 0, "first_person_commitment", False

    if matches(message, PROPOSAL_PATTERNS):
        return (
            "Proposal",
            1,
            "explicit_action_invitation_or_recommendation",
            False
        )

    next_message_accepts = matches(
        following,
        NEXT_ACCEPTANCE_PATTERNS
    )

    if matches(message, WEAK_CUE_PATTERNS) and next_message_accepts:
        return (
            "Proposal",
            1,
            "contextual_invitation_supported_by_next_message",
            False
        )

    if matches(message, WEAK_CUE_PATTERNS):
        return (
            "Other",
            0,
            "weak_cue_without_identifiable_action",
            True
        )

    return "Other", 0, "no_proposal_function_detected", False


# ============================================================
# V5.5.6 CORRECTIONS
# ============================================================

V556_ACCEPTANCE_PATTERNS = [
    r"तुम्हारी बात सही है",
    r"मैं भी देखना चाहता हूँ",
    r"मैं भी देखना चाहता हूं",
    r"बेस्ट आइडिया है",
]

EXPLICIT_WAIT_ACTION_PATTERNS = [
    r"इंतजार\s*कर",
    r"इंतज़ार\s*कर",
    r"थोड़ा\s*और\s*इंतजार",
    r"थोड़ा\s*और\s*इंतज़ार",
]

VAGUE_ACTION_PATTERNS = [
    r"कुछ करना पड़ेगा",
    r"कुछ करना होगा",
    r"कुछ तो करना पड़ेगा",
    r"कुछ तो करना होगा",
]


def classify_v5_5_6(message, old_function, old_indicator, old_ambiguous):

    function = old_function
    indicator = old_indicator
    reason = "retained_v5_5_5_classification"
    ambiguous = old_ambiguous

    if matches(message, V556_ACCEPTANCE_PATTERNS):
        function = "Acceptance"
        indicator = 0
        reason = "contextual_acceptance_of_existing_suggestion"
        ambiguous = False

    elif matches(message, EXPLICIT_WAIT_ACTION_PATTERNS):
        function = "Proposal"
        indicator = 1
        reason = "explicit_advice_recommending_waiting"
        ambiguous = False

    elif matches(message, VAGUE_ACTION_PATTERNS):
        function = "Other"
        indicator = 0
        reason = "unspecified_action_without_concrete_recommendation"
        ambiguous = False

    return function, indicator, reason, ambiguous


# ============================================================
# V5.5.7 CORRECTIONS
# ============================================================

ADVICE_PATTERNS = [
    r"तुझे\s+अपने\s+दिल\s+की\s+सुननी\s+चाहिए",
    r"तुम्हें\s+.*\s+करना\s+चाहिए",
    r"तुझे\s+.*\s+करना\s+चाहिए",
    r"तुम\s+.*\s+कर\s+सकते\s+हो",
    r"तू\s+.*\s+कर\s+सकता\s+है",
    r"जो\s+तुझे\s+सही\s+लगे",
    r"जो\s+तुम्हें\s+सही\s+लगे",
    r"मेरी\s+सलाह\s+है",
    r"मैं\s+सुझाव\s+दूंगा",
    r"मैं\s+सुझाव\s+दूंगी",
    r"i\s+suggest",
    r"you\s+should",
    r"you\s+must",
    r"i\s+recommend",
    r"my\s+advice",
]

NON_PROPOSAL_PATTERNS = [
    r"तू\s+बहुत\s+अच्छा\s+है",
    r"तुम\s+बहुत\s+अच्छे\s+हो",
    r"बहुत\s+अच्छा\s+यार",
    r"वाह\s+यार",
    r"तू\s+तो\s+philosopher\s+हो\s+गया",
    r"मुझे\s+लगता\s+है\s+कि",
]


def classify_v5_5_7(message, old_function, old_indicator, old_ambiguous):

    function = old_function
    indicator = old_indicator
    reason = "retained_v5_5_6_classification"
    ambiguous = old_ambiguous

    if matches(message, ADVICE_PATTERNS):
        function = "Proposal"
        indicator = 1
        reason = "explicit_advice_or_actionable_recommendation"
        ambiguous = False

    elif matches(message, NON_PROPOSAL_PATTERNS):
        function = "Other"
        indicator = 0
        reason = "non_actionable_opinion_or_compliment"
        ambiguous = False

    return function, indicator, reason, ambiguous


# ============================================================
# V5.5.8.1 REFINED CONTEXT-AWARE CORRECTIONS
# ============================================================

# These patterns intentionally require an identifiable action. A bare
# "चलो", "let's", or "आओ" is not sufficient to establish a proposal.
V558_DIRECT_PROPOSAL_PATTERNS = [
    r"\bhow about\s+(?:we\s+)?(?:trying|going|meeting|having|ordering|checking|watching|visiting|taking)\b",
    r"\bwe could\s+(?:meet|go|try|check|order|watch|visit|take|start)\b",
    r"\blet'?s\s+(?:check|meet|order|start|go|try|watch|visit|take|have)\b",
    r"\bshall we\s+(?:go|meet|try|check|order|watch|start)\b",
    r"\byou should\s+\w+",
    r"\byou could\s+\w+",
    r"\bi suggest\b",
    r"\bi recommend\b",
    r"तुम्हें\s+.{1,100}\s+(?:करना चाहिए|जाना चाहिए|देखना चाहिए|लेना चाहिए)",
    r"तुझे\s+.{1,100}\s+(?:करना चाहिए|जाना चाहिए|देखना चाहिए|लेना चाहिए)",
    r"तुम\s+एक बार\s+.{1,100}\s+(?:try कर सकते हो|कर सकते हो|देख सकते हो|जा सकते हो)",
    r"तुम एक बार वहां जा सकते हो",
    r"तुम एक बार वहाँ जा सकते हो",
    r"चलो\s+(?:अब\s+)?(?:हम\s+)?(?:मिलते हैं|कॉफी पीते हैं|coffee पीते हैं|शुरू करते हैं|शुरू करें|मेन्यू देखते हैं|menu देखते हैं|देखते हैं|खेलते हैं|ऑर्डर करते हैं|order करते हैं|बुकिंग करते हैं)",
    r"चलो\s+(?:एक बार\s+)?(?:मेन्यू|menu|बुकिंग|booking|कॉफी|coffee|मूवी|movie|गेम|game)",
    r"मेरे साथ\s+(?:चलो|आओ)",
    r"क्या हम\s+.{1,100}\s+(?:चलें|करें|जाएं|जाएँ)\??",
]

V558_ADVICE_PATTERNS = [
    r"तुम्हें\s+.{1,100}\s+करना चाहिए",
    r"तुझे\s+.{1,100}\s+करना चाहिए",
    r"तुम\s+.{1,100}\s+कर सकते हो",
    r"तू\s+.{1,100}\s+कर सकता है",
    r"जो तुम्हें सही लगे",
    r"जो तुझे सही लगे",
    r"मेरी सलाह है",
    r"मैं सुझाव दूंगा",
    r"मैं सुझाव दूंगी",
    r"\byou should\b",
    r"\byou could\b",
    r"\bi suggest\b",
    r"\bi recommend\b",
    r"\bmy advice\b",
]

# First-person intention/undertaking is a commitment, not a proposal,
# unless the message independently contains a suggestion directed outward.
V558_COMMITMENT_PATTERNS = [
    r"^मैं\s+.{0,70}(?:करूंगा|करूँगा|करूंगी|करूँगी|करता हूं|करता हूँ|कर देती हूं|कर देती हूँ|कर देता हूं|कर देता हूँ)",
    r"^मैं\s+(?:कल\s+)?(?:आऊंगा|आऊँगा|आऊंगी|आऊँगी|मिलूंगा|मिलूँगा|मिलूंगी|मिलूँगी|कोशिश करूंगा|कोशिश करूँगा)",
    r"^i\s+(?:will|\'ll)\s+\w+",
    r"^i\s+am going to\s+\w+",
    r"^चलो[, ]+मैं\s+.{0,70}(?:करता हूं|करता हूँ|करूंगा|करूँगा|कोशिश करता हूं|कोशिश करता हूँ)",
]

V558_ACCEPTANCE_PATTERNS = [
    r"^(?:हाँ|हां|जी हाँ|जी हां|बिल्कुल|ठीक है|ओके|okay|ok|sure|yes|agreed)(?:$|[\s,.!?])",
    r"^(?:तुम्हारी बात सही है|बेस्ट आइडिया है|अच्छा आइडिया है|यह तो अच्छा आइडिया है)",
    r"^(?:मैं भी तैयार हूं|मैं भी तैयार हूँ|मैं भी आ रहा हूं|मैं भी आ रहा हूँ|पक्का|तैयार हूं|तैयार हूँ)",
    r"^चलो[, ]+(?:ठीक है|बिल्कुल|करते हैं|चलते हैं)(?:$|[,.! ])",
]

V558_PREVIOUS_PROPOSAL_PATTERNS = [
    r"क्या\s+हम\s+.{1,100}\s+(?:चलें|करें|जाएं|जाएँ)",
    r"(?:चलो|चलें|चलते हैं)\s+.{1,100}(?:मिलते हैं|पीते हैं|देखते हैं|करते हैं|शुरू करें|शुरू करते हैं|ऑर्डर करते हैं|order करते हैं)",
    r"\b(?:how about|we could|let'?s|shall we)\b.{1,100}(?:meet|go|try|check|order|watch|start|visit)",
    r"(?:तुम्हें|तुझे)\s+.{1,100}(?:करना चाहिए|जाना चाहिए|देखना चाहिए)",
]

V558_NON_PROPOSAL_PATTERNS = [
    r"मुझे लगता है(?: कि)?\s+.{0,100}(?:अच्छा|बढ़िया|सही)\s+(?:है|होगा)",
    r"\bthat sounds (?:great|good|nice)\b",
    r"\bwhat a (?:steal|deal)\b",
]


def classify_v5_5_8_1(row):
    message = normalize(row["message"])
    previous = normalize(row["previous_message"])

    old_function = row["proposal_function_v5_5_7"]
    old_indicator = int(row["proposal_indicator_v5_5_7"])
    old_ambiguous = to_bool(row["proposal_ambiguous_v5_5_7"])

    # 1. A clear first-person undertaking is a commitment unless the
    # same message also contains an outward-directed recommendation.
    if matches(message, V558_COMMITMENT_PATTERNS) and not matches(
        message, V558_ADVICE_PATTERNS
    ):
        return "Commitment", 0, "v5581_first_person_commitment", False

    # 2. Preserve explicit advice and recommendations.
    if matches(message, V558_ADVICE_PATTERNS):
        return "Proposal", 1, "v5581_explicit_advice_or_recommendation", False

    # 3. Clear conversational transition should not become a proposal.
    if matches(message, TRANSITION_PATTERNS) or re.search(
        r"^चलो\s+(?:फिर\s+)?कल\s+बात\s+करते\s+हैं", message
    ):
        return (
            "Conversational Transition",
            0,
            "v5581_conversational_transition",
            False
        )

    # 3. Preserve the original V5.5.7 actionable proposal patterns.
    # This prevents a weak cue such as 'चलो' from erasing a proposal
    # when the same message contains an action recognized by V5.5.7.
    if matches(message, PROPOSAL_PATTERNS):
        return "Proposal", 1, "v5581_actionable_invitation_preserved_from_v557_patterns", False

    # 4. Apply the newer direct English/Hindi suggestion patterns.
    if matches(message, V558_DIRECT_PROPOSAL_PATTERNS):
        return "Proposal", 1, "v5581_new_actionable_suggestion", False

    # 5. Detect acceptance only when previous message has a specific
    # proposal and the current message does not introduce a new action.
    previous_has_specific_proposal = matches(
        previous, V558_PREVIOUS_PROPOSAL_PATTERNS
    )
    if previous_has_specific_proposal and matches(
        message, V558_ACCEPTANCE_PATTERNS
    ):
        return "Acceptance", 0, "v5581_acceptance_of_previous_proposal", False

    # 7. A weak cue is ambiguous only when no actionable pattern was found.
    if matches(message, WEAK_CUE_PATTERNS):
        return "Other", 0, "v5581_weak_cue_without_detectable_action", True

    # 8. Retain the V5.5.7 result when no V5.5.8.1 rule applies.
    return old_function, old_indicator, "v5581_retained_v557_classification", old_ambiguous


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("V5.5.8.1 CORRECTED DIAGNOSTIC CLASSIFICATION RUN")
    print("=" * 70)

    print("\n[1/7] Loading independent sample...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    sample = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")

    if len(sample) != 300:
        raise ValueError(f"Expected 300 rows, found {len(sample)}")

    if sample["validation_id"].duplicated().any():
        raise ValueError("Duplicate validation IDs detected.")

    if sample["conversation_id"].nunique() != 300:
        raise ValueError("Expected 300 unique conversations.")

    print("Loaded 300 independent examples.")

    print("\n[2/7] Verifying source context against V5.4...")

    v54 = pd.read_csv(
        V54_FILE,
        encoding="utf-8-sig",
        usecols=[
            "conversation_id",
            "message_position",
            "speaker",
            "message",
            "previous_message",
            "next_message"
        ]
    )

    keys = ["conversation_id", "message_position"]

    sample["conversation_id"] = sample["conversation_id"].astype(str)
    v54["conversation_id"] = v54["conversation_id"].astype(str)

    if v54.duplicated(keys).any():
        raise ValueError("Duplicate V5.4 message keys.")

    check = sample.merge(
        v54,
        on=keys,
        how="left",
        suffixes=("_sample", "_v54"),
        validate="one_to_one"
    )

    for column in ["speaker", "message", "previous_message", "next_message"]:
        left = check[f"{column}_sample"].fillna("").astype(str)
        right = check[f"{column}_v54"].fillna("").astype(str)

        if not left.equals(right):
            raise ValueError(f"Context mismatch detected in {column}.")

    if check["message_v54"].isna().any():
        raise ValueError("Some sample messages did not match V5.4.")

    print("All 300 messages and contexts matched V5.4.")

    print("\n[3/7] Applying V5.5.5 base classification...")

    base_results = sample.apply(
        classify_v5_5_5,
        axis=1,
        result_type="expand"
    )

    base_results.columns = [
        "proposal_function_v5_5_5",
        "proposal_indicator_v5_5_5",
        "proposal_decision_reason_v5_5_5",
        "proposal_ambiguous_v5_5_5"
    ]

    sample = pd.concat([sample, base_results], axis=1)

    print("\n[4/7] Applying V5.5.6 corrections...")

    v556_results = sample.apply(
        lambda row: classify_v5_5_6(
            normalize(row["message"]),
            row["proposal_function_v5_5_5"],
            int(row["proposal_indicator_v5_5_5"]),
            to_bool(row["proposal_ambiguous_v5_5_5"])
        ),
        axis=1,
        result_type="expand"
    )

    v556_results.columns = [
        "proposal_function_v5_5_6",
        "proposal_indicator_v5_5_6",
        "proposal_decision_reason_v5_5_6",
        "proposal_ambiguous_v5_5_6"
    ]

    sample = pd.concat([sample, v556_results], axis=1)

    print("\n[5/7] Applying V5.5.7 corrections...")

    v557_results = sample.apply(
        lambda row: classify_v5_5_7(
            normalize(row["message"]),
            row["proposal_function_v5_5_6"],
            int(row["proposal_indicator_v5_5_6"]),
            to_bool(row["proposal_ambiguous_v5_5_6"])
        ),
        axis=1,
        result_type="expand"
    )

    v557_results.columns = [
        "proposal_function_v5_5_7",
        "proposal_indicator_v5_5_7",
        "proposal_decision_reason_v5_5_7",
        "proposal_ambiguous_v5_5_7"
    ]

    sample = pd.concat([sample, v557_results], axis=1)

    sample["prediction_changed_v5_5_6_to_v5_5_7"] = (
        sample["proposal_indicator_v5_5_6"]
        != sample["proposal_indicator_v5_5_7"]
    )

    print("\n[6/8] Applying V5.5.8.1 refinements...")

    v558_results = sample.apply(
        classify_v5_5_8_1,
        axis=1,
        result_type="expand"
    )

    v558_results.columns = [
        "proposal_function_v5_5_8_1",
        "proposal_indicator_v5_5_8_1",
        "proposal_decision_reason_v5_5_8_1",
        "proposal_ambiguous_v5_5_8_1"
    ]

    sample = pd.concat([sample, v558_results], axis=1)

    sample["prediction_changed_v5_5_7_to_v5_5_8_1"] = (
        sample["proposal_indicator_v5_5_7"]
        != sample["proposal_indicator_v5_5_8_1"]
    )

    sample["function_changed_v5_5_7_to_v5_5_8_1"] = (
        sample["proposal_function_v5_5_7"]
        != sample["proposal_function_v5_5_8_1"]
    )

    print("\n[7/8] Validating predictions...")

    if len(sample) != 300:
        raise ValueError("Output row count changed.")

    if sample["validation_id"].nunique() != 300:
        raise ValueError("Validation ID uniqueness failure.")

    if not sample["proposal_indicator_v5_5_7"].isin([0, 1]).all():
        raise ValueError("Invalid V5.5.7 binary predictions.")

    if not sample["proposal_indicator_v5_5_8_1"].isin([0, 1]).all():
        raise ValueError("Invalid V5.5.8.1 binary predictions.")

    if not (sample["annotation_status"] == "Pending").all():
        raise ValueError("Annotation status changed unexpectedly.")

    if sample["manual_proposal_label"].notna().any():
        raise ValueError("Manual labels must remain blank.")

    if sample["conversation_id"].nunique() != 300:
        raise ValueError("Conversation uniqueness failure.")

    print("All 300 predictions validated.")
    print("All annotations remain pending.")

    print("\n[8/8] Saving V5.5.8.1 predictions and comparison...")

    sample.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    comparison_columns = [
        "validation_id", "conversation_id", "message_position", "speaker",
        "message", "previous_message", "next_message",
        "proposal_function_v5_5_7", "proposal_indicator_v5_5_7",
        "proposal_decision_reason_v5_5_7", "proposal_ambiguous_v5_5_7",
        "proposal_function_v5_5_8_1", "proposal_indicator_v5_5_8_1",
        "proposal_decision_reason_v5_5_8_1", "proposal_ambiguous_v5_5_8_1",
        "prediction_changed_v5_5_7_to_v5_5_8_1",
        "function_changed_v5_5_7_to_v5_5_8_1"
    ]
    sample[comparison_columns].to_csv(
        COMPARISON_CSV, index=False, encoding="utf-8-sig"
    )

    function_counts = sample["proposal_function_v5_5_8_1"].value_counts().to_dict()
    binary_counts = sample["proposal_indicator_v5_5_8_1"].value_counts().sort_index().to_dict()

    report = {
        "version": "V5.5.8.1",
        "evaluation_type": "diagnostic_comparison_on_previous_300_example_sample",
        "reference_status": "AI-assisted annotations exist separately; this script does not use them as independent human gold labels",
        "total_examples": len(sample),
        "unique_conversations": int(
            sample["conversation_id"].nunique()
        ),
        "previous_pilot_conversation_overlap": 0,
        "v5_4_sampling_strata": {
            str(k): int(v)
            for k, v in sample["sampling_stratum_v5_4"]
            .value_counts()
            .sort_index()
            .items()
        },
        "function_distribution": {
            str(k): int(v)
            for k, v in function_counts.items()
        },
        "binary_prediction_distribution": {
            str(k): int(v)
            for k, v in binary_counts.items()
        },
        "ambiguous_examples": int(sample["proposal_ambiguous_v5_5_8_1"].sum()),
        "changed_binary_predictions_v5_5_7_to_v5_5_8_1": int(sample["prediction_changed_v5_5_7_to_v5_5_8_1"].sum()),
        "changed_function_predictions_v5_5_7_to_v5_5_8_1": int(sample["function_changed_v5_5_7_to_v5_5_8_1"].sum()),
        "v5_5_7_baseline_preserved_in_output": True,
        "independent_generalization_estimate": False,
        "rules_modified": True
    }

    OUTPUT_JSON.write_text(
        json.dumps(report, ensure_ascii=False, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("V5.5.8.1 DIAGNOSTIC CLASSIFICATION RUN COMPLETED")
    print("=" * 70)

    print("\nFUNCTION DISTRIBUTION:")
    print(sample["proposal_function_v5_5_8_1"].value_counts())

    print("\nBINARY PREDICTION DISTRIBUTION:")
    print(sample["proposal_indicator_v5_5_8_1"].value_counts())

    print(
        "\nAMBIGUOUS EXAMPLES:",
        report["ambiguous_examples"]
    )

    print(
        "\nCHANGED BINARY PREDICTIONS FROM V5.5.7:",
        report["changed_binary_predictions_v5_5_7_to_v5_5_8_1"]
    )

    print("\nCHANGED BINARY PREDICTIONS:", report["changed_binary_predictions_v5_5_7_to_v5_5_8_1"])
    print("\nOUTPUT FILES:")
    print(OUTPUT_CSV)
    print(OUTPUT_JSON)
    print(COMPARISON_CSV)

    print("\nV5.5.7 baseline columns are retained in the output.")
    print("This is a diagnostic run on the previously reviewed 300-example sample, not fresh independent validation.")
    print("=" * 70)


if __name__ == "__main__":
    main()
