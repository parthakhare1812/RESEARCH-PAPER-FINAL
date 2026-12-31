
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "Dialogue_Summarization" / "analysis"

INPUT_FILE = ANALYSIS / "v5_5_8_7_fresh_validation_sample_300.csv"
V54_FILE = ANALYSIS / "message_information_features_v5_4.csv"

OUTPUT_CSV = ANALYSIS / "v5_5_8_8_fresh_validation_predictions_300.csv"
OUTPUT_JSON = ANALYSIS / "v5_5_8_8_fresh_validation_predictions_300.json"

COMPARISON_CSV = ANALYSIS / "v5_5_8_8_fresh_validation_baseline_comparison_300.csv"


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
# V5.5.8.7 SYSTEMATIC FUNCTION-DISAMBIGUATION RULES
# ============================================================

V5587_TRANSITION_PATTERNS = [
    r"^चलो\s+(?:फिर\s+)?कल\s+बात\s+करते\s+हैं",
    r"^(?:चलो\s+)?बाद में बात करते हैं",
    r"^(?:चलो\s+)?फिर बात करते हैं",
]

V5587_ABSTRACT_ENCOURAGEMENT_PATTERNS = [
    r"(?:positive soch|positive सोच)\s+रखो",
    r"optimism\s+रखो",
    r"stay optimistic",
    r"थोड़ा\s+optimistic\s+रहो",
    r"थोड़ा\s+आशावादी\s+रहो",
]

V5587_ADVICE_PATTERNS = [
    r"तुम्हें\s+.{1,100}\s+(?:करना चाहिए|जाना चाहिए|देखना चाहिए|लेना चाहिए)",
    r"तुझे\s+.{1,100}\s+(?:करना चाहिए|जाना चाहिए|देखना चाहिए|लेना चाहिए)",
    r"तुम\s+.{1,100}\s+(?:कर सकते हो|करो|रखो)",
    r"तू\s+.{1,100}\s+(?:कर सकता है|करो)",
    r"तुम भी\s+मेहनत करो",
    r"मेहनत करो",
    r"\byou should\b",
    r"\byou could\b",
    r"\bi suggest\b",
    r"\bi recommend\b",
    r"मेरी सलाह है",
    r"मैं सुझाव दूंगा",
    r"मैं सुझाव दूंगी",
]

# First-person future/volitional commitments. These are intentionally
# separate from advice patterns so "मैं सुझाव दूंगा" remains a Proposal.
V5587_COMMITMENT_PATTERNS = [
    r"^(?:whatever[,\s]+)?i(?:\s+will|'ll)\s+\w+",
    r"^(?:whatever[,\s]+)?i\s+am going to\s+\w+",
    r"^okay[, ]+bro[, ]+मैं\s+.{0,90}(?:कर दूंगा|कर दूँगा|करूंगा|करूँगा|करूंगी|करूँगी)",
    r"^मैं\s+.{0,100}(?:कर दूंगा|कर दूँगा|करूंगा|करूँगा|करूंगी|करूँगी|करता हूं|करता हूँ|करती हूं|करती हूँ|कर देता हूं|कर देता हूँ|कर देती हूं|कर देती हूँ)",
    r"^मैं\s+.{0,80}(?:देखूंगा|देखूँगा|देखूंगी|देखूँगी|लूंगा|लूँगा|लूंगी|लूँगी|रखूंगा|रखूँगा|निभाऊंगा|निभाऊँगा)",
    r"^मैं\s+(?:कल\s+)?(?:आऊंगा|आऊँगा|आऊंगी|आऊँगी|मिलूंगा|मिलूँगा|मिलूंगी|मिलूँगी|कोशिश करूंगा|कोशिश करूँगा)",
    r"^चलो[, ]+मैं\s+.{0,80}(?:करता हूं|करता हूँ|करूंगा|करूँगा|कोशिश करता हूं|कोशिश करता हूँ)",
]

# Contextual first-person responsibility-taking commitments.
# These patterns intentionally detect a commitment in a later clause,
# e.g. "तुम आराम करो और मैं सब देख लूंगा".
# They do not match "मैं सुझाव दूंगा", which remains actionable advice.
V5587_CONTEXTUAL_COMMITMENT_PATTERNS = [
    r"मैं\s+.{0,100}(?:बुक\s*कर\s*लूंगा|बुक\s*कर\s*लूँगा|बुक\s*कर\s*लूंगी|बुक\s*कर\s*लूँगी)",
    r"मैं\s+.{0,100}(?:देख\s*लूंगा|देख\s*लूँगा|देखूंगा|देखूँगा|देखूंगी|देखूँगी)",
    r"मैं\s+.{0,100}(?:संभाल\s*लूंगा|संभाल\s*लूँगा|संभालूंगा|संभालूँगा|संभाल\s*लूंगी|संभाल\s*लूँगी)",
    r"मैं\s+.{0,100}(?:कर\s*दूंगा|कर\s*दूँगा|कर\s*दूंगी|कर\s*दूँगी)",
    r"मैं\s+.{0,100}(?:करूंगा|करूँगा|करूंगी|करूँगी)",
    r"मैं\s+.{0,100}(?:निभाऊंगा|निभाऊँगा|निभाऊंगी|निभाऊँगी)",
]

V5587_ACTION_PATTERNS = [
    # English/Hinglish suggestions with an identifiable action.
    r"\bhow about\s+(?:we\s+)?(?:trying|going|meeting|having|ordering|checking|watching|visiting|taking)\b",
    r"\bwe could\s+(?:meet|go|try|check|order|watch|visit|take|start)\b",
    r"\blet'?s\s+(?:check|meet|order|start|go|try|watch|visit|take|have|move|talk)\b",
    r"\bshall we\s+(?:go|meet|try|check|order|watch|start|talk)\b",
    r"\blet'?s take\s+(?:a\s+)?(?:detour|walk|look)\b",
    r"\blet'?s talk to\b",
    r"\b(?:you should|you could)\s+\w+",
    r"\bi suggest\b",
    r"\bi recommend\b",

    # Hindi/Hinglish advice and action invitations.
    r"तुम्हें\s+.{1,100}\s+(?:करना चाहिए|जाना चाहिए|देखना चाहिए|लेना चाहिए)",
    r"तुझे\s+.{1,100}\s+(?:करना चाहिए|जाना चाहिए|देखना चाहिए|लेना चाहिए)",
    r"तुम\s+एक बार\s+.{1,100}\s+(?:try कर सकते हो|कर सकते हो|देख सकते हो|जा सकते हो)",
    r"मेरे साथ\s+(?:चलो|आओ)",
    r"क्या हम\s+.{1,100}\s+(?:चलें|करें|जाएं|जाएँ)\??",
    r"चलो\s*.{1,100}(?:लेते हैं|लेते है|लें|खरीदते हैं|खरीद लें|खरीदें|जाएं|जाएँ|जाए|जाये|चलते हैं|चलें|खेलते हैं|खेलने जाएं|खेलने जाएँ|घूमने चलते हैं|खाते हैं|पीते हैं|देखते हैं|करते हैं|करें|शुरू करें|शुरू करते हैं|मिलते हैं|ऑर्डर करते हैं|order करते हैं|मंगवा लेते हैं|कर लेते हैं)",
    r"चलो\s+(?:धनबाद|मथुरा|हिल स्टेशन|hill station|मॉल|mall|पार्क|park|library|शॉप|shop|momico)\s+(?:जाएं|जाएँ|चलें|चलते हैं|जाते हैं)",
    r"hill station\s+चलोगे\??",
    r"चलो\s+साथ में\s+चलो",
    r"चलो\s+कहीं घूमने चलते हैं",
    r"चलो\s+गेम खेलने जाएं",
    r"चलो\s+कल शाम को library में मिलते हैं",
    r"चलो\s+नाचने जाएं",
    r"चलो\s+नाचें",
    r"चलो\s+बाहर चलते हैं",
    r"चलो\s+कहीं और चलते हैं",
    r"चलो\s+फाइनल का मैच देखने जाएं",
    r"चलो\s+गेम खेलने जाएं",
]

# A previous turn must contain an actual action/suggestion. A bare "चलो",
# "करें", destination mention, or "let's" alone is not enough.
V5587_PREVIOUS_PROPOSAL_PATTERNS = [
    r"क्या\s+हम\s+.{1,100}\s+(?:चलें|करें|जाएं|जाएँ)\??",
    r"(?:चलो|चलें|चलते हैं)\s+.{1,100}(?:मिलते हैं|पीते हैं|देखते हैं|करते हैं|शुरू करें|शुरू करते हैं|चलते हैं|जाते हैं|खेलते हैं|खाते हैं)",
    r"\b(?:how about|we could|let'?s|shall we)\b.{1,100}\b(?:meet|go|try|check|order|watch|start|visit|talk)\b",
    r"(?:तुम्हें|तुझे)\s+.{1,100}(?:करना चाहिए|जाना चाहिए|देखना चाहिए)",
    r"सॉल्यूशन तो यही है कि हम दोनों मिलके काम करें",
    r"चलो एक coffee लेते हैं",
    r"चलो\s+अब दोनों फोन की फोटो खींचते हैं",
    r"चलो अब पेमेंट कर देते हैं",
    r"चलो\s+(?:फिर\s+)?चलते हैं",
    r"(?:मैं तो बहुत भूखा हूँ|मैं तो बहुत भूखा हूं).{0,30}चलो$",
]

V5587_DEFERENCE_PATTERNS = [
    r"^(?:चलो[, ]+)?(?:यार[, ]*)?जैसे तुम बोलो(?:$|[,.!?\s])",
    r"^(?:चलो[, ]+)?(?:जो तुम कहो|जैसा तुम कहो|तुम जैसा कहो)",
    r"^(?:ठीक है[, ]+)?तुम्हारी मर्जी",
]

V5587_SIMPLE_ACCEPTANCE_PATTERNS = [
    r"^(?:हाँ|हां|जी हाँ|जी हां|बिल्कुल|ठीक है|ओके|okay|ok|sure|yes|agreed)(?:$|[\s,.!?])",
    r"^(?:तुम्हारी बात सही है|बेस्ट आइडिया है|अच्छा आइडिया है|यह तो अच्छा आइडिया है)",
    r"^(?:मैं भी तैयार हूं|मैं भी तैयार हूँ|मैं भी आ रहा हूं|मैं भी आ रहा हूँ|पक्का|तैयार हूं|तैयार हूँ)",
]

V5587_NON_PROPOSAL_PATTERNS = [
    r"फिंगर्स क्रॉस्ड",
    r"\bfingers crossed\b",
    r"मुझे लगता है(?: कि)?\s+.{0,100}(?:अच्छा|बढ़िया|सही)\s+(?:है|होगा)",
    r"\bthat sounds (?:great|good|nice)\b",
    r"\bwhat a (?:steal|deal)\b",
]

def previous_message_has_proposal_v5584(previous):
    return matches(previous, V5587_PREVIOUS_PROPOSAL_PATTERNS)



# Explicit collaborative proposal cues used to resolve mixed-function messages.
# These must describe a shared/actionable proposal, not merely begin with "चलो".
V5587_COLLABORATIVE_PROPOSAL_PATTERNS = [
    r"^चलो\s+(?!मैं\b).{1,80}(?:decide\s+करें|चलते\s+हैं|चलें|जाएं|जाएँ|जाए|जाये|खेलने\s+जाएं|खेलने\s+जाएँ|नाचने\s+जाएं|नाचें|मिलते\s+हैं|शुरू\s+करें|शुरू\s+करते\s+हैं|घूमने\s+चलते\s+हैं|पीते\s+हैं|खाते\s+हैं|देखने\s+जाएं|देखते\s+हैं|करें|करते\s+हैं)",
    r"^let'?s\s+(?:go|meet|try|check|order|watch|start|visit|talk|take)\b",
    r"^we\s+could\s+(?:meet|go|try|check|order|watch|visit|take|start)\b",
    r"^how\s+about\s+(?:we\s+)?(?:trying|going|meeting|having|ordering|checking|watching|visiting|taking)\b",
]

def has_collaborative_proposal_before_commitment(message):
    """Detect a shared proposal in the clause before a separate commitment."""
    first_clause = re.split(r",|\s+और\s+मैं\b", message, maxsplit=1)[0].strip()
    return matches(first_clause, V5587_COLLABORATIVE_PROPOSAL_PATTERNS)


def classify_v5_5_8_7(row):
    message = normalize(row["message"])
    previous = normalize(row["previous_message"])
    old_function = row["proposal_function_v5_5_7"]
    old_indicator = int(row["proposal_indicator_v5_5_7"])
    old_ambiguous = to_bool(row["proposal_ambiguous_v5_5_7"])

    previous_has_proposal = previous_message_has_proposal_v5584(previous)

    # 1. Conversational transitions.
    if matches(message, V5587_TRANSITION_PATTERNS):
        return "Conversational Transition", 0, "v5587_conversational_transition", False

    # 2. Preserve an explicit collaborative proposal when a later clause
    # separately expresses the speaker's personal commitment.
    if (
        has_collaborative_proposal_before_commitment(message)
        and matches(message, V5587_CONTEXTUAL_COMMITMENT_PATTERNS + V5587_COMMITMENT_PATTERNS)
    ):
        return "Proposal", 1, "v5587_collaborative_proposal_with_personal_commitment", False

    # 3. A concrete first-person responsibility-taking action is a Commitment,
    # even when advice to another person appears earlier in the same message.
    if matches(message, V5587_CONTEXTUAL_COMMITMENT_PATTERNS):
        return "Commitment", 0, "v5587_contextual_first_person_responsibility_commitment", False

    # 4. Abstract encouragement without a concrete recommended action is Other.
    if matches(message, V5587_ABSTRACT_ENCOURAGEMENT_PATTERNS):
        return "Other", 0, "v5587_abstract_encouragement_without_action", False

    # 5. Advice/recommendations remain proposals when no concrete personal
    # responsibility-taking commitment is present.
    if matches(message, V5587_ADVICE_PATTERNS):
        return "Proposal", 1, "v5587_advice_or_actionable_recommendation", False

    # 5. First-person future intentions are commitments.
    if matches(message, V5587_COMMITMENT_PATTERNS):
        return "Commitment", 0, "v5587_first_person_commitment", False

    # 6. Non-actionable reactions must not become Acceptance merely because
    # the previous turn contains a weak invitation cue.
    if matches(message, V5587_NON_PROPOSAL_PATTERNS):
        return "Other", 0, "v5587_non_actionable_reaction", False

    # 7. Explicit deference is Acceptance only when an earlier proposal exists.
    if matches(message, V5587_DEFERENCE_PATTERNS):
        return "Acceptance", 0, "v5587_deference_or_acceptance", False

    # 8. Acknowledgement + action: classify as Acceptance only if the current
    # message accepts/follows an identifiable previous proposal. A new action
    # after an open question remains a Proposal.
    agreement_prefix = bool(re.match(
        r"^(?:हाँ|हां|जी हाँ|जी हां|बिल्कुल|ठीक है|ओके|okay|ok|sure|yes|agreed)"
        r"(?:$|[\s,.!?])",
        message,
        flags=re.IGNORECASE
    ))
    has_new_action = matches(message, V5587_ACTION_PATTERNS) or matches(message, PROPOSAL_PATTERNS)
    open_prompt_previous = bool(re.search(
        r"(?:क्या करें|क्या प्लान करें|कोई गेम खेलें|मैं तो confused हूँ|मैं तो confused हूं)",
        previous
    ))
    if previous_has_proposal and agreement_prefix and not open_prompt_previous:
        return "Acceptance", 0, "v5587_acceptance_of_previous_proposal", False

    # 9. Short agreement without an actionable continuation.
    if previous_has_proposal and matches(message, V5587_SIMPLE_ACCEPTANCE_PATTERNS):
        return "Acceptance", 0, "v5587_simple_acceptance_of_previous_proposal", False

    # 10. Current-turn actionable proposal. This also catches "okay, let's talk
    # to..." when the previous turn was not itself a proposal.
    if has_new_action:
        return "Proposal", 1, "v5587_new_actionable_proposal", False

    # 11. Preserve the V5.5.7 non-proposal and fallback behavior.
    if matches(message, NON_PROPOSAL_PATTERNS):
        return "Other", 0, "v5587_non_actionable_opinion_or_compliment", False

    if matches(message, WEAK_CUE_PATTERNS):
        return "Other", 0, "v5587_weak_cue_without_identifiable_action", True

    return old_function, old_indicator, "v5587_retained_v557_classification", old_ambiguous




# ============================================================
# V5.5.8.8 EXPERIMENTAL CLASSIFIER
# ============================================================

V5588_IDIOMATIC_OTHER_PATTERNS = [
    r"^चलो\s*(?:भाई\s*)?देखते हैं(?:\s+क्या होता है)?$",
    r"^चलो\s+कुछ करें$",
    r"^चलो\s+next part का इंतजार करें$",
    r"^चलो देखते हैं क्या होता है$",
]

V5588_TRANSITION_PATTERNS = [
    r"^चलो[, ]*अब\s+कल\s+बात करते हैं",
    r"^चलो[, ]*फिर\s+बात करते हैं",
    r"^चलो[, ]*अब\s+बाद में बात करते हैं",
]

V5588_ACCEPTANCE_PREFIX = re.compile(
    r"^(?:हाँ|हां|जी हाँ|जी हां|बिल्कुल|ठीक है|ओके|okay|ok|sure|yes|agreed|"
    r"अच्छा सुझाव है|अच्छा आइडिया है|यह सही है)",
    re.IGNORECASE
)

V5588_ACTIONABLE_PATTERNS = [
    r"चलो\s+कहीं घूमने चलते हैं",
    r"चलो\s+फिर\s+मॉल चलें",
    r"चलो\s+कल मिलते हैं",
    r"चलो\s+पैदल चलें",
    r"चलो\s+बाहर चलते हैं",
    r"चलो\s+.*(?:घूमने चलते हैं|चलते हैं|चलें|मिलते हैं|पीते हैं|खाते हैं|खेलते हैं|शुरू करें|शुरू करते हैं)",
    r"\blet'?s\s+(?:grab|have|go|meet|discuss|talk|start|order|watch|visit|try)\b",
    r"\bhow about\s+(?:we\s+)?(?:meet|go|try|discuss|grab|have)\b",
    r"क्या हम\s+.{2,120}\s+(?:कर सकते हैं|पूरा कर सकते हैं|चलें|करें)\??",
    r"तुम\s+एक बार\s+.{1,100}(?:try कर सकते हो|कर सकते हो|देख सकते हो|जा सकते हो)",
    r"तुम्हें\s+.{1,100}(?:करना चाहिए|जाना चाहिए|देखना चाहिए|लेना चाहिए)",
    r"अपना\s+resume\s+आज\s+update\s+करो\s+और\s+मुझे\s+भेजो",
    r"तुम\s+.{1,100}(?:करो|भेजो|जाओ|देखो|अपडेट करो)",
    r"ठीक है[, ]*और उसके बाद\s+फिल्म भी देखते हैं",
]

V5588_PERSONAL_COMMITMENT = [
    r"^मैं\s+.{0,80}(?:करूँगा|करूंगा|कर लूंगा|कर लूँगा|आऊंगा|आऊँगा|जाऊंगा|जाऊँगा|कोशिश करूँगा|try करूँगा)",
    r"^मैं कर लूंगा$",
    r"^मैं try करूँगा$",
]

def classify_v5_5_8_8(row):
    """Experimental V5.5.8.8 semantic precedence classifier."""
    message = normalize(row.get("message", ""))
    previous = normalize(row.get("previous_message", ""))
    following = normalize(row.get("next_message", ""))

    old_function = row.get("proposal_function_v5_5_7", "Other")
    old_indicator = int(row.get("proposal_indicator_v5_5_7", 0))
    old_ambiguous = to_bool(row.get("proposal_ambiguous_v5_5_7", False))

    # Acknowledgement of an identifiable existing plan takes precedence.
    same_plan = bool(previous and (
        ("मॉल" in previous and "मॉल" in message) or
        ("कल मिलते" in previous and "कल मिलते" in message) or
        ("शुरू" in previous and "शुरू" in message) or
        ("चलो ऐसा" in previous and "चलो ऐसा" in message)
    ))
    previous_is_open_prompt = bool(re.search(
        r"(?:मुझे समझ नहीं आ रहा अब क्या करें|अब क्या करें|क्या प्लान करें|मैं confused हूँ|मैं confused हूं)",
        previous, re.IGNORECASE
    ))
    prior_is_actionable = not previous_is_open_prompt and (
        previous_message_has_proposal_v5584(previous)
        or bool(re.search(r"(?:चलते हैं|चलें|करें|जाएं|जाएँ)\??$", previous))
        or bool(re.search(r"(?:selected|already decided|payment is next|plan is set)", previous, re.IGNORECASE))
    )
    explicit_acceptance = bool(V5588_ACCEPTANCE_PREFIX.search(message))
    finalized_execution = bool(re.search(
        r"^(?:okay|ok)\\s+done[, ]+now\\s+let'?s\\s+go\\s+pay",
        message, re.IGNORECASE
    )) and bool(re.search(r"(?:selected|decided|payment is next)", previous, re.IGNORECASE))
    refers_to_plan = bool(re.search(
        r"(?:यही\s+(?:plan|प्लान|सही)|ऐसा ही|वही\s+करते|तैयार हूँ|तैयार हूं)",
        message, re.IGNORECASE
    ))

    if finalized_execution or (same_plan and (explicit_acceptance or message.startswith("चलो"))) or (
        explicit_acceptance and prior_is_actionable
    ):
        # Preserve a genuinely new action added after accepting the prior plan.
        added_action = bool(re.search(
            r"(?:और उसके बाद|उसके बाद).*(?:फिल्म|movie|चलें|देखें|करें)",
            message, re.IGNORECASE
        ))
        if added_action:
            return "Proposal", 1, "v5588_new_action_added_to_acceptance", False
        return "Acceptance", 0, "v5588_acceptance_precedes_action_wording", False

    if refers_to_plan:
        return "Acceptance", 0, "v5588_explicit_plan_acceptance", False

    # Conversation postponement/closure is not a proposal.
    if matches(message, V5588_TRANSITION_PATTERNS):
        return "Conversational Transition", 0, "v5588_conversation_postponement", False

    # Idiomatic/vague uses of चलो do not identify an actionable proposal.
    if matches(message, V5588_IDIOMATIC_OTHER_PATTERNS):
        return "Other", 0, "v5588_non_actionable_idiom_or_vague_action", False

    # Personal commitment is distinct from recommending another person's action.
    if matches(message, V5588_PERSONAL_COMMITMENT):
        return "Commitment", 0, "v5588_personal_intention_or_promise", False

    # Concrete actionable advice/instructions and indirect invitations.
    if matches(message, V5588_ACTIONABLE_PATTERNS):
        return "Proposal", 1, "v5588_actionable_recommendation_or_invitation", False

    # Existing V5.5.8.7 rules retain behavior not explicitly refined here.
    return classify_v5_5_8_7(row)


def run_v5587_regression_tests():
    """Guard mixed collaborative-proposal and personal-commitment decisions."""
    cases = [
        ("बस, अब तुम आराम करो और मैं सब देख लूंगा, बाद में मिलते हैं",
         "Commitment", "v5587_contextual_first_person_responsibility_commitment"),
        ("हाँ बिल्कुल यार, तुम भी मेहनत करो और मैं भी, बस फिर देखना हम कैसे टॉप करते हैं",
         "Proposal", "v5587_advice_or_actionable_recommendation"),
        ("बिल्कुल, positive soch रखो और बस हो जाएगा!",
         "Other", "v5587_abstract_encouragement_without_action"),
        ("चलो भाई, थोड़ा optimism रखो, शायद हम जीत जाएं",
         "Other", "v5587_abstract_encouragement_without_action"),
        ("हाँ बिल्कुल यार, तुम भी मेहनत करो और मैं भी, बस फिर देखना हम कैसे टॉप करते हैं",
         "Proposal", "v5587_advice_or_actionable_recommendation"),
        ("तुम्हें रोज़ अभ्यास करना चाहिए",
         "Proposal", "v5587_advice_or_actionable_recommendation"),
        ("मैं सुझाव दूंगा कि तुम वहाँ जाओ",
         "Proposal", "v5587_advice_or_actionable_recommendation"),
        ("मैं कल आऊंगा", "Commitment", "v5587_first_person_commitment"),
        ("चलो Decide करें, मैं भी देखूंगा",
         "Proposal", "v5587_collaborative_proposal_with_personal_commitment"),
        ("मैं कल सब देख लूंगा", "Commitment", "v5587_contextual_first_person_responsibility_commitment"),
        ("तुम आराम करो और मैं सब संभाल लूंगा",
         "Commitment", "v5587_contextual_first_person_responsibility_commitment"),
        ("चलो बाहर चलते हैं, मैं टिकट बुक कर लूंगा",
         "Proposal", "v5587_collaborative_proposal_with_personal_commitment"),
        ("चलो मैं कोशिश करूँगा", "Commitment", "v5587_contextual_first_person_responsibility_commitment"),
    ]

    for message, expected_function, expected_reason in cases:
        row = {
            "message": message,
            "previous_message": "",
            "proposal_function_v5_5_7": "Other",
            "proposal_indicator_v5_5_7": 0,
            "proposal_ambiguous_v5_5_7": False,
        }
        actual = classify_v5_5_8_7(row)
        if actual[0] != expected_function or actual[2] != expected_reason:
            raise AssertionError(
                f"V5.5.8.7 regression failed for {message!r}: "
                f"expected ({expected_function}, {expected_reason}), got {actual}"
            )

    print("V5.5.8.7 targeted regression tests passed:", len(cases))


# ============================================================
# MAIN
# ============================================================

def main():

    run_v5587_regression_tests()

    print("=" * 70)
    print("V5.5.8.7 FRESH VALIDATION PREDICTION RUN")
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

    required_sample_columns = {"sampling_stratum_v5_4", "annotation_status",
                               "manual_proposal_label", "human_proposal_function"}
    missing_columns = required_sample_columns - set(sample.columns)
    if missing_columns:
        raise ValueError(f"Fresh sample is missing required columns: {sorted(missing_columns)}")

    stratum_counts = sample["sampling_stratum_v5_4"].value_counts().to_dict()
    if stratum_counts != {0: 150, 1: 150}:
        raise ValueError(f"Expected 150 examples in each stratum, found {stratum_counts}")

    if sample["conversation_id"].duplicated().any():
        raise ValueError("Duplicate conversations detected in fresh sample.")

    # Verify that no conversation from the earlier pilot or diagnostic samples
    # has entered the fresh validation set.
    exclusion_files = [
        ANALYSIS / "v5_5_7_independent_validation_sample_300.csv",
        ANALYSIS / "message_information_features_v5_5_7_pilot.csv",
        ANALYSIS / "v5_3_independent_proposal_validation.csv",
    ]
    excluded_conversations = set()
    for exclusion_file in exclusion_files:
        if not exclusion_file.exists():
            raise FileNotFoundError(
                f"Required exclusion file is missing: {exclusion_file}"
            )
        exclusion_df = pd.read_csv(
            exclusion_file, encoding="utf-8-sig", usecols=["conversation_id"]
        )
        excluded_conversations.update(
            exclusion_df["conversation_id"].dropna().astype(str)
        )

    overlap = set(sample["conversation_id"].astype(str)) & excluded_conversations
    if overlap:
        raise ValueError(
            f"Fresh sample overlaps {len(overlap)} previously used conversations."
        )

    print("Loaded 300 fresh validation examples.")
    print("Verified 300 unique conversations and 150/150 sampling strata.")
    print("Verified zero overlap with the earlier pilot and diagnostic samples.")

    print("\n[2/8] Verifying fresh-sample exclusions and V5.4 context...")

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

    print("\n[6/8] Applying frozen V5.5.8.8 experimental classification rules...")

    v5583_results = sample.apply(
        classify_v5_5_8_8,
        axis=1,
        result_type="expand"
    )

    v5583_results.columns = [
        "proposal_function_v5_5_8_8",
        "proposal_indicator_v5_5_8_8",
        "proposal_decision_reason_v5_5_8_8",
        "proposal_ambiguous_v5_5_8_8"
    ]

    sample = pd.concat([sample, v5583_results], axis=1)

    sample["prediction_changed_v5_5_7_to_v5_5_8_8"] = (
        sample["proposal_indicator_v5_5_7"]
        != sample["proposal_indicator_v5_5_8_8"]
    )

    sample["function_changed_v5_5_7_to_v5_5_8_8"] = (
        sample["proposal_function_v5_5_7"]
        != sample["proposal_function_v5_5_8_8"]
    )

    print("\n[7/8] Validating predictions...")

    if len(sample) != 300:
        raise ValueError("Output row count changed.")

    if sample["validation_id"].nunique() != 300:
        raise ValueError("Validation ID uniqueness failure.")

    if not sample["proposal_indicator_v5_5_7"].isin([0, 1]).all():
        raise ValueError("Invalid V5.5.7 binary predictions.")

    if not sample["proposal_indicator_v5_5_8_8"].isin([0, 1]).all():
        raise ValueError("Invalid V5.5.8.7 binary predictions.")

    if not (sample["annotation_status"] == "Pending").all():
        raise ValueError("Annotation status changed unexpectedly.")

    if sample["manual_proposal_label"].notna().any():
        raise ValueError("Manual labels must remain blank.")

    if sample["conversation_id"].nunique() != 300:
        raise ValueError("Conversation uniqueness failure.")

    print("All 300 predictions validated.")
    print("All annotations remain pending.")

    print("\n[8/8] Saving fresh-validation predictions and baseline comparison...")

    sample.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    comparison_columns = [
        "validation_id", "conversation_id", "message_position", "speaker",
        "message", "previous_message", "next_message",
        "sampling_stratum_v5_4",
        "proposal_function_v5_5_7", "proposal_indicator_v5_5_7",
        "proposal_decision_reason_v5_5_7", "proposal_ambiguous_v5_5_7",
        "proposal_function_v5_5_8_8", "proposal_indicator_v5_5_8_8",
        "proposal_decision_reason_v5_5_8_8", "proposal_ambiguous_v5_5_8_8",
        "prediction_changed_v5_5_7_to_v5_5_8_8",
        "function_changed_v5_5_7_to_v5_5_8_8"
    ]
    sample[comparison_columns].to_csv(
        COMPARISON_CSV, index=False, encoding="utf-8-sig"
    )

    function_counts = sample["proposal_function_v5_5_8_8"].value_counts().to_dict()
    binary_counts = sample["proposal_indicator_v5_5_8_8"].value_counts().sort_index().to_dict()

    report = {
        "version": "V5.5.8.7",
        "evaluation_type": "fresh_300_message_stratified_sample_predictions_pending_annotation",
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
        "ambiguous_examples": int(sample["proposal_ambiguous_v5_5_8_8"].sum()),
        "changed_binary_predictions_v5_5_7_to_v5_5_8_8": int(sample["prediction_changed_v5_5_7_to_v5_5_8_8"].sum()),
        "changed_function_predictions_v5_5_7_to_v5_5_8_8": int(sample["function_changed_v5_5_7_to_v5_5_8_8"].sum()),
        "v5_5_7_baseline_preserved_in_output": True,
        "fresh_sample": True,
        "human_annotations_completed": False,
        "independent_generalization_estimate": False,
        "rules_modified": True
    }

    OUTPUT_JSON.write_text(
        json.dumps(report, ensure_ascii=False, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("V5.5.8.7 FRESH VALIDATION PREDICTION RUN COMPLETED")
    print("=" * 70)

    print("\nFUNCTION DISTRIBUTION:")
    print(sample["proposal_function_v5_5_8_8"].value_counts())

    print("\nBINARY PREDICTION DISTRIBUTION:")
    print(sample["proposal_indicator_v5_5_8_8"].value_counts())

    print(
        "\nAMBIGUOUS EXAMPLES:",
        report["ambiguous_examples"]
    )

    print(
        "\nCHANGED BINARY PREDICTIONS FROM V5.5.7:",
        report["changed_binary_predictions_v5_5_7_to_v5_5_8_8"]
    )

    print("\nCHANGED BINARY PREDICTIONS:", report["changed_binary_predictions_v5_5_7_to_v5_5_8_8"])
    print("\nOUTPUT FILES:")
    print(OUTPUT_CSV)
    print(OUTPUT_JSON)
    print(COMPARISON_CSV)

    print("\nV5.5.7 baseline columns are retained in the output.")
    print("Predictions were generated on a fresh, conversation-disjoint sample. Human annotations are still pending; no performance estimate is available yet.")
    print("=" * 70)


if __name__ == "__main__":
    main()


# ============================================================
# V5.5.8.9 EXPERIMENTAL RULE-ENGINEERING CANDIDATE
# This is a new wrapper. V5.5.8.8 remains unchanged and callable.
# ============================================================

V5589_NON_ACTIONABLE_IDIOM = [
    r"^चलो[, ]*देखते हैं(?: क्या होता है)?[.!।?]*$",
    r"^चलो[, ]*कुछ करें[.!।?]*$",
]

V5589_TRANSITION = [
    r"^चलो[, ]*अब कल बात करते हैं[.!।?]*$",
    r"^चलो[, ]*अब बाद में बात करते हैं[.!।?]*$",
    r"^चलो[, ]*फिर बात करते हैं[.!।?]*$",
]

V5589_FIRST_PERSON_COMMITMENT = [
    r"^(?:हाँ[, ]*|हां[, ]*|okay[, ]*|ok[, ]*)?मैं\s+.{0,100}(?:दूँगा|दूंगा|दूँगी|दूंगी|करूँगा|करूंगा|करूँगी|करूंगी|आऊँगा|आऊंगा|आऊँगी|आऊंगी|जाऊँगा|जाऊंगा|जाऊँगी|जाऊंगी|भेज दूँगा|भेज दूंगा|भेज दूँगी|भेज दूंगी|कर लूँगा|कर लूंगा|कर लूँगी|कर लूंगी|करूँगा|करूंगा|करूँगी|करूंगी)",
    r"^(?:yes[, ]*|yeah[, ]*)?i(?:'ll| will)\s+\w+",
    r"^i am going to\s+\w+",
]

V5589_ACTIONABLE_QUESTION = [
    r"^क्या\s+हम\s+.{2,150}(?:कर सकते हैं|पूरा कर सकते हैं|समझ सकते हैं|करें|चलें|जाएं|जाएँ)\??[.!।?]*$",
    r"^क्या\s+तुम\s+मुझे\s+.{2,100}(?:दिखा|बता|समझा|सिखा)\s+सकते\s+हो\??[.!।?]*$",
    r"^can\s+you\s+.{2,100}\??$",
    r"^could\s+we\s+.{2,100}\??$",
]

V5589_ACTIONABLE_ADVICE = [
    r"^तुम चाहो तो\s+.{2,120}(?:कर लो|कर लेना|जाकर|बात कर लो|पूछ लो)[.!।]*$",
    r"^तुम्हें\s+.{1,120}(?:करना चाहिए|जाना चाहिए|देखना चाहिए|लेना चाहिए)[.!।]*$",
    r"^आज\s+.{1,80}(?:आराम कर|review कर|अभ्यास कर|पढ़ो|लिखो|भेजो|करो)[.!।]*$",
    r"^.{1,80}(?:आराम कर|गलतियाँ review करना|गलतियां review करना)[.!।]*$",
    r"^you should\s+.{2,120}$",
    r"^i suggest\s+.{2,120}$",
]

V5589_ENGLISH_COLLABORATIVE = [
    r"^let'?s\s+(?:compare|discuss|review|plan|decide|work|study|meet|go|try|start|watch|visit)\b",
    r"^how about\s+(?:we\s+)?(?:compare|discuss|review|plan|meet|go|try|start)\b",
    r"^we could\s+(?:compare|discuss|review|plan|meet|go|try|start)\b",
]

def classify_v5_5_8_9(row):
    """Experimental contextual wrapper; does not modify V5.5.8.8."""
    message = normalize(row.get("message", ""))
    previous = normalize(row.get("previous_message", ""))
    following = normalize(row.get("next_message", ""))

    old = classify_v5_5_8_8(row)

    # A short idiomatic 'wait and see' is not an actionable proposal.
    if matches(message, V5589_NON_ACTIONABLE_IDIOM):
        return "Other", 0, "v5589_non_actionable_wait_and_see_idiom", False

    # Explicit conversational closure/postponement.
    if matches(message, V5589_TRANSITION):
        return "Conversational Transition", 0, "v5589_conversation_closure_or_postponement", False

    # A topic pivot introduced by 'चलो' and followed by an information question
    # is a transition, not a proposal. Do not capture actionable how/what-to-do questions.
    if re.match(r"^चलो[, ]+", message) and re.search(
        r"(?:कैसी चल रही है|कैसा चल रहा है|कैसे हो|क्या हाल है|salary|weather|क्या हुआ)\??[.!।?]*$",
        message, re.IGNORECASE
    ):
        return "Conversational Transition", 0, "v5589_topic_pivot_information_question", False

    # Explicit acceptance of an earlier actionable suggestion, unless the
    # current turn adds a distinct new actionable activity.
    previous_is_open_prompt = bool(re.search(
        r"(?:मुझे समझ नहीं आ रहा अब क्या करें|अब क्या करें|क्या प्लान करें|मैं confused हूँ|मैं confused हूं|मैं तो confused हूँ|मैं तो confused हूं)",
        previous, re.IGNORECASE
    ))
    prior_actionable = bool(previous) and not previous_is_open_prompt and (
        previous_message_has_proposal_v5584(previous)
        or bool(re.search(r"(?:देखते हैं|चलते हैं|चलें|निकलें|करें|जाएं|जाएँ|जाए|जाये|movie|मूवी|मॉल|café|कैफे)\??[.!।?]*$", previous, re.IGNORECASE))
    )
    affirmative = bool(re.match(
        r"^(?:हाँ|हां|जी हाँ|जी हां|बिल्कुल|ठीक है|okay|ok|yes|yeah|sure|agreed)(?:$|[\s,.!?])",
        message, re.IGNORECASE
    ))
    adds_new_action = bool(re.search(
        r"(?:और|साथ में|इसके अलावा|उसके बाद|रास्ते में).{0,100}(?:कर लेते हैं|करें|चलें|देखें|खाते हैं|पीते हैं|चलते हैं|नाश्ता|breakfast|movie|फिल्म)",
        message, re.IGNORECASE
    ))
    if prior_actionable and affirmative and not adds_new_action:
        return "Acceptance", 0, "v5589_contextual_acceptance_of_prior_proposal", False
    if prior_actionable and affirmative and adds_new_action:
        return "Proposal", 1, "v5589_acceptance_plus_new_actionable_suggestion", False

    # First-person future undertaking is Commitment, not Proposal.
    if matches(message, V5589_FIRST_PERSON_COMMITMENT):
        return "Commitment", 0, "v5589_first_person_future_commitment", False

    # Generalizable question-form requests and collaborative planning proposals.
    if matches(message, V5589_ACTIONABLE_QUESTION):
        return "Proposal", 1, "v5589_actionable_question_or_request", False
    if matches(message, V5589_ENGLISH_COLLABORATIVE):
        return "Proposal", 1, "v5589_collaborative_actionable_plan", False

    # Actionable recommendations and instructions.
    if matches(message, V5589_ACTIONABLE_ADVICE):
        return "Proposal", 1, "v5589_actionable_advice_or_instruction", False

    return old
