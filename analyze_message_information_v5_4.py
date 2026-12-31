
import json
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

INPUT_FILE = PROJECT_DIR / "data" / "train_conversations.csv"
OUTPUT_DIR = PROJECT_DIR / "analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_OUTPUT = OUTPUT_DIR / "message_information_features_v5_4.csv"
JSON_OUTPUT = OUTPUT_DIR / "message_information_analysis_v5_4.json"

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {INPUT_FILE}")


# ==================================================
# 2. FEATURE PATTERNS
# ==================================================

FLAGS = re.IGNORECASE


def compile_many(patterns):
    return [re.compile(p, FLAGS) for p in patterns]


FEATURE_PATTERNS = {

    "question": compile_many([
        r"\?",
        r"？",
        r"\b(?:why|what|when|where|how|who|whom|whose|which)\b",
        r"(?<!\w)(?:क्या|क्यों|कब|कहाँ|कहां|कैसे|कौन|किसे|किसका|कितना|कितनी|कितने)(?!\w)"
    ]),

    "negation_indicator": compile_many([
        r"\b(?:not|never|no|none|nothing|neither|nor)\b",
        r"\b(?:don't|doesn't|didn't|isn't|aren't|wasn't|weren't|haven't|hasn't|hadn't|can't|cannot|couldn't|wouldn't|shouldn't|won't|mustn't)\b",
        r"(?<!\w)(?:नहीं|नही|मत)(?!\w)"
    ]),

    "proposal_indicator": [],

    "tentative_future_indicator": compile_many([
        r"\b(?:might|may|could possibly)\s+(?:go|come|meet|visit|try|do|make|take|call|travel|start|join|plan|work|study)\b",
        r"\b(?:thinking of|thinking about|considering)\s+(?:going|coming|meeting|visiting|trying|doing|making|taking|calling|travelling|traveling|starting|joining)\b",
        r"\b(?:maybe|perhaps|probably)\s+(?:we|i|you|they)\s+(?:can|could|will|might|may)\b",
        r"(?<!\w)(?:शायद|हो सकता है|संभव है)(?!\w).{0,65}(?:जाऊँ|जाऊं|जाएँ|जाएं|आऊँ|आऊं|मिलें|करें|करूँ|करूं|शुरू करें|देखें|जाने|आने|मिलने|करने)",
        r"(?<!\w)(?:सोच रहा हूँ|सोच रही हूँ|सोच रहे हैं|विचार कर रहा हूँ|विचार कर रही हूँ)(?!\w).{0,65}(?:जाने|आने|मिलने|करने|शुरू करने|देखने)",
        r"(?<!\w)(?:जाने|आने|मिलने|करने|शुरू करने|देखने)(?:\s+\w+){0,4}\s+की\s+सोच\s+(?:रहा हूँ|रही हूँ|रहे हैं)(?!\w)",
        r"(?<!\w)(?:आज|कल|परसों|next weekend|इस weekend).{0,35}(?:के लिए|को लेकर)\s+सोच\s+रहे हैं(?!\w)"
    ]),

    "definite_future_indicator": compile_many([
        r"\b(?:i|we|you|they|he|she)\s+(?:will|shall)\s+(?:go|come|meet|visit|try|do|make|take|call|travel|start|join|send|finish|complete|study|work|talk|see|check|help)\b",
        r"\b(?:i['’]ll|we['’]ll|you['’]ll|they['’]ll)\s+(?:go|come|meet|visit|try|do|make|take|call|travel|start|join|send|finish|complete|study|work|talk|see|check|help)\b",
        r"\b(?:going to|planning to|plan to|intend to)\s+(?:go|come|meet|visit|try|do|make|take|call|travel|start|join|send|finish|complete|study|work|talk|see|check|help)\b",
        r"(?<!\w)(?:करूँगा|करूंगा|करूँगी|करूंगी|जाऊँगा|जाऊंगा|जाऊँगी|जाऊंगी|आऊँगा|आऊंगा|आऊँगी|आऊंगी|मिलूँगा|मिलूंगा|मिलूँगी|मिलूंगी|देखूँगा|देखूंगा|देखूँगी|देखूंगी|भेजूँगा|भेजूंगा|बताऊँगा|बताऊंगा|करेंगे|जाएँगे|जाएंगे)(?!\w)",
        r"(?<!\w)(?:आएंगे|आएँगे|आएगी|आएगा|होगा|होगी|होंगे)(?!\w)"
    ]),

    "explicit_promise_indicator": compile_many([
        r"\bi promise(?: you)?\b",
        r"\bi give you my word\b",
        r"\bi pledge\b",
        r"\bi guarantee\b",
        r"(?<!\w)(?:मैं वादा करता हूँ|मैं वादा करती हूँ|वादा करता हूँ|वादा करती हूँ|मैं वादा करता हूं|मैं वादा करती हूं|मैं प्रतिज्ञा करता हूँ|मैं प्रतिज्ञा करती हूँ)(?!\w)"
    ])
}


# ==================================================
# 3. TEMPORAL FEATURES
# ==================================================

WEEKDAY_PATTERN = re.compile(
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b"
    r"|(?<!\w)(?:सोमवार|मंगलवार|बुधवार|गुरुवार|शुक्रवार|शनिवार|रविवार)(?!\w)",
    FLAGS
)

RELATIVE_DAY_PATTERN = re.compile(
    r"\b(?:today|tomorrow|yesterday|day after tomorrow|day before yesterday)\b"
    r"|(?<!\w)(?:आज|कल|परसों)(?!\w)",
    FLAGS
)

NUMERIC_DATE_PATTERN = re.compile(
    r"(?<!\d)(?:"
    r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"
    r"|"
    r"\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"
    r")(?!\d)"
)

CLOCK_TIME_PATTERN = re.compile(
    r"(?<!\d)(?:"
    r"(?:0?[1-9]|1[0-2]):[0-5]\d\s*(?:a\.?m\.?|p\.?m\.?)"
    r"|"
    r"(?:[01]?\d|2[0-3]):[0-5]\d"
    r"|"
    r"(?:0?[1-9]|1[0-2])\s*(?:a\.?m\.?|p\.?m\.?)"
    r")(?!\w)",
    FLAGS
)

TIME_OF_DAY_PATTERN = re.compile(
    r"\b(?:morning|afternoon|evening|night|noon|midnight)\b"
    r"|(?<!\w)(?:सुबह|सवेरे|दोपहर|शाम|रात|मध्यरात्रि)(?!\w)",
    FLAGS
)


# ==================================================
# 4. NUMERICAL FEATURES
# ==================================================

NUMERIC_RANGE_PATTERN = re.compile(
    r"(?<![\w.])\d+(?:\.\d+)?\s*[-–—]\s*\d+(?:\.\d+)?(?![\w.])"
)

QUANTITY_PATTERN = re.compile(
    r"(?<!\w)\d+(?:\.\d+)?\s*"
    r"(?:kg|kgs|g|gm|gms|km|kms|m|cm|mm|"
    r"hours?|hrs?|minutes?|mins?|seconds?|secs?|"
    r"days?|weeks?|months?|years?|"
    r"rupees?|rs\.?|inr|percent|%|people|persons?|"
    r"items?|pieces?|books?|times?)\b",
    FLAGS
)


# ==================================================
# 5. NEGATION EXCLUSIONS
# ==================================================

NEGATION_IDIOM_EXCLUSIONS = [
    re.compile(r"(?<!\w)कोई\s+बात\s+नहीं(?!\w)", FLAGS),
    re.compile(r"(?<!\w)कोई\s+दिक्कत\s+नहीं(?!\w)", FLAGS),
    re.compile(r"(?<!\w)कोई\s+समस्या\s+नहीं(?!\w)", FLAGS),
    re.compile(r"(?<!\w)क्यों\s+नहीं(?!\w)", FLAGS)
]


# ==================================================
# 6. MESSAGE EXTRACTION
# ==================================================

MESSAGE_PATTERN = re.compile(
    r"(User|Assistant):\s*(.*?)(?=\n(?:User|Assistant):|$)",
    re.DOTALL
)


def extract_messages(conversation):
    return MESSAGE_PATTERN.findall(str(conversation))


def has_any(text, patterns):
    return int(any(pattern.search(text) for pattern in patterns))


# ==================================================
# 7. V5.4 PROPOSAL DETECTION
# ==================================================

PROPOSAL_EXPLICIT_PATTERNS = compile_many([
    r"\blet['’]s\b",
    r"\bhow about\b",
    r"\bwhy don['’]t we\b",
    r"\bshall we\b",
    r"\bi suggest\b",
    r"\bi recommend\b",
    r"(?<!\w)(?:मेरा सुझाव|सुझाव है|क्यों न)(?!\w)"
])

PROPOSAL_ACTION_PATTERNS = compile_many([

    r"(?<!\w)चलो\s+(?:हम\s+)?(?:आज|कल|परसों|कहीं|वहाँ|वहां|घर|बाहर|साथ|मिलकर|पढ़ाई|बैठकर)",

    r"(?<!\w)चलो\s+.{1,55}(?:करें|जाएँ|जाएं|देखें|मिलें|चलें)(?!\w)",

    r"(?<!\w)आओ\s+(?:आज|कल|घर|बाहर|मिलकर|साथ)(?!\w)",

    r"(?<!\w)(?:चलें|मिलें)\s+(?:क्या|साथ|आज|कल)(?!\w)",

    r"(?<!\w)(?:क्यों न)\s+.{1,60}(?:करें|जाएँ|जाएं|देखें|मिलें|try करें)(?!\w)",

    r"(?<!\w)(?:तुम|आप)\s+.{0,35}(?:कर सकते हो|कर सकती हो|कर सकते हैं)(?!\w)",

    r"(?<!\w)(?:try कर|ट्राई कर|एक बार .{0,20}करके देख)(?!\w)",

    r"(?<!\w)(?:शेयर|share)\s+करोगे(?:\s+क्या)?\s*\?",

    r"(?<!\w)(?:चलो|आओ)\s+साथ\s+.{1,45}"

])


ACCEPTANCE_ONLY_PATTERN = re.compile(
    r"^\s*(?:हाँ|हां|जी|ठीक है|अच्छा|बिल्कुल|सही है|ओके|okay|ok|"
    r"sure|yes|yeah|yep|alright|all right|sounds good)"
    r"(?:[\s,!.।-]*(?:यार|भाई|ठीक है|बिल्कुल|चलो|ओके|okay|ok))*"
    r"[\s,!.।-]*$",
    FLAGS
)


PERSONAL_COMMITMENT_PATTERN = re.compile(
    r"^\s*(?:मैं|मुझे|i|i['’]ll|i will)\s+"
    r".{0,45}(?:कर लूँगा|कर लूंगा|कर लूँगी|कर लूंगी|"
    r"देख लूँगा|देख लूंगा|बता दूँगा|बता दूंगा|"
    r"करूँगा|करूंगा|करूँगी|करूंगी|"
    r"will do|will check|will call|will see|will try)\b",
    FLAGS
)


GENERIC_TRANSITION_PATTERN = re.compile(
    r"^\s*(?:चलो यार|चलो ठीक है|चलो फिर|चल यार|"
    r"आओ यार|चलो देखते हैं|चलते हैं यार)"
    r"[\s,!.।-]*$",
    FLAGS
)


def detect_proposal(message, previous_message=""):

    text = str(message).strip()
    previous = str(previous_message).strip()

    explicit = has_any(text, PROPOSAL_EXPLICIT_PATTERNS)
    actionable = has_any(text, PROPOSAL_ACTION_PATTERNS)

    candidate = int(bool(explicit or actionable))

    if not candidate:
        return 0, 0, "no_proposal_cue"

    if ACCEPTANCE_ONLY_PATTERN.fullmatch(text):
        return 0, 1, "acceptance_only"

    if PERSONAL_COMMITMENT_PATTERN.search(text) and not explicit:
        return 0, 1, "personal_commitment"

    if GENERIC_TRANSITION_PATTERN.fullmatch(text) and not explicit:
        return 0, 1, "generic_transition"

    if (
        previous
        and ACCEPTANCE_ONLY_PATTERN.match(text)
        and has_any(
            previous,
            PROPOSAL_EXPLICIT_PATTERNS + PROPOSAL_ACTION_PATTERNS
        )
        and not actionable
    ):
        return 0, 1, "acceptance_of_previous_proposal"

    return 1, 1, "proposal_candidate"


def detect_negation(message):

    cleaned = message

    for pattern in NEGATION_IDIOM_EXCLUSIONS:
        cleaned = pattern.sub(" ", cleaned)

    return has_any(
        cleaned,
        FEATURE_PATTERNS["negation_indicator"]
    )


# ==================================================
# 8. HYPOTHETICAL FUTURE FILTER
# ==================================================

HYPOTHETICAL_PATTERN = re.compile(
    r"(?<!\w)(?:"
    r"if|suppose|what if|in case|"
    r"अगर|यदि|मान लो|मान लीजिए|"
    r"कल्पना करो|कल्पना कीजिए"
    r")(?!\w)",
    FLAGS
)


def detect_definite_future(message):

    detected = has_any(
        message,
        FEATURE_PATTERNS["definite_future_indicator"]
    )

    if not detected:
        return 0

    if HYPOTHETICAL_PATTERN.search(message):
        return 0

    return 1


# ==================================================
# 9. FEATURE DETECTION
# ==================================================

def detect_features(message, previous_message=""):

    features = {
        name: has_any(message, patterns)
        for name, patterns in FEATURE_PATTERNS.items()
        if name != "proposal_indicator"
    }

    proposal_label, proposal_candidate, proposal_reason = detect_proposal(
        message,
        previous_message
    )

    features["proposal_indicator"] = proposal_label

    features["proposal_candidate_v5_4"] = proposal_candidate

    features["proposal_decision_reason_v5_4"] = proposal_reason

    features["negation_indicator"] = detect_negation(message)

    features["definite_future_indicator"] = (
        detect_definite_future(message)
    )

    features["weekday_reference"] = int(
        bool(WEEKDAY_PATTERN.search(message))
    )

    features["relative_day_reference"] = int(
        bool(RELATIVE_DAY_PATTERN.search(message))
    )

    features["numeric_date_reference"] = int(
        bool(NUMERIC_DATE_PATTERN.search(message))
    )

    features["clock_time_reference"] = int(
        bool(CLOCK_TIME_PATTERN.search(message))
    )

    features["time_of_day_reference"] = int(
        bool(TIME_OF_DAY_PATTERN.search(message))
    )

    features["quantity_reference"] = int(
        bool(QUANTITY_PATTERN.search(message))
    )

    features["numeric_range_reference"] = int(
        bool(NUMERIC_RANGE_PATTERN.search(message))
    )

    features["relative_day_ambiguous_candidate"] = int(
        bool(re.search(r"(?<!\w)कल(?!\w)", message))
    )

    features["time_of_day_night_candidate"] = int(
        bool(re.search(r"\bgame\s+night\b", message, flags=FLAGS))
    )

    return features


# ==================================================
# 10. LOAD DATASET
# ==================================================

df = pd.read_csv(
    INPUT_FILE,
    dtype={"conversation_id": str}
)

required_columns = {"conversation_id", "conversation"}

missing_columns = required_columns - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Input CSV is missing columns: {sorted(missing_columns)}"
    )


# ==================================================
# 11. PROCESS ALL MESSAGES
# ==================================================

records = []

for _, row in df.iterrows():

    messages = [
        (speaker, message.strip())
        for speaker, message in extract_messages(row["conversation"])
        if message.strip()
    ]

    for index, (speaker, message) in enumerate(messages):

        previous_message = (
            messages[index - 1][1] if index > 0 else ""
        )

        next_message = (
            messages[index + 1][1]
            if index + 1 < len(messages)
            else ""
        )

        features = detect_features(message, previous_message)

        records.append({
            "conversation_id": row["conversation_id"],
            "message_position": index + 1,
            "speaker": speaker,
            "message": message,
            "previous_message": previous_message,
            "next_message": next_message,
            "word_count": len(message.split()),
            **features
        })


messages_df = pd.DataFrame(records)

if messages_df.empty:
    raise ValueError(
        "No messages were extracted. Check the conversation format."
    )


# ==================================================
# 12. FEATURE GROUPS
# ==================================================

FEATURE_NAMES = list(FEATURE_PATTERNS.keys()) + [
    "weekday_reference",
    "relative_day_reference",
    "numeric_date_reference",
    "clock_time_reference",
    "time_of_day_reference",
    "quantity_reference",
    "numeric_range_reference",
    "relative_day_ambiguous_candidate",
    "time_of_day_night_candidate"
]

FEATURE_GROUPS = {

    "interrogative_information": ["question"],

    "negation_and_constraints": ["negation_indicator"],

    "proposals": ["proposal_indicator"],

    "future_oriented_information": [
        "tentative_future_indicator",
        "definite_future_indicator"
    ],

    "explicit_promises": ["explicit_promise_indicator"],

    "temporal_information": [
        "weekday_reference",
        "relative_day_reference",
        "numeric_date_reference",
        "clock_time_reference",
        "time_of_day_reference"
    ],

    "numerical_information": [
        "quantity_reference",
        "numeric_range_reference"
    ]
}


# ==================================================
# 13. STATISTICAL SUMMARY
# ==================================================

summary = {

    "version": "V5.4",

    "input_file": str(INPUT_FILE),

    "total_conversations": int(len(df)),

    "total_messages": int(len(messages_df)),

    "average_messages_per_conversation": round(
        len(messages_df) / len(df), 2
    ),

    "interpretation_note": (
        "Regex outputs are candidate linguistic indicators, not validated semantic labels. "
        "V5.4 proposal detection uses narrower candidate patterns and limited contextual "
        "exclusions; it remains heuristic and requires independent validation."
    ),

    "overall_features": {},

    "feature_groups": {},

    "speaker_features": {}
}


for feature in FEATURE_NAMES:

    detected = int(messages_df[feature].sum())

    summary["overall_features"][feature] = {

        "messages_detected": detected,

        "percentage": round(
            detected / len(messages_df) * 100, 2
        )
    }


for group, features in FEATURE_GROUPS.items():

    group_mask = messages_df[features].any(axis=1)

    summary["feature_groups"][group] = {

        "messages_detected": int(group_mask.sum()),

        "percentage": round(
            group_mask.mean() * 100, 2
        )
    }


# ==================================================
# 14. SPEAKER-WISE ANALYSIS
# ==================================================

for speaker in ["User", "Assistant"]:

    speaker_df = messages_df[
        messages_df["speaker"] == speaker
    ]

    speaker_summary = {

        "total_messages": int(len(speaker_df)),

        "average_words": (
            round(float(speaker_df["word_count"].mean()), 2)
            if not speaker_df.empty else 0
        ),

        "features": {}
    }

    for feature in FEATURE_NAMES:

        detected = int(speaker_df[feature].sum())

        speaker_summary["features"][feature] = {

            "messages_detected": detected,

            "percentage": (
                round(
                    detected / len(speaker_df) * 100, 2
                )
                if not speaker_df.empty else 0
            )
        }

    summary["speaker_features"][speaker] = speaker_summary


# ==================================================
# 15. SAVE V5.4 OUTPUTS
# ==================================================

messages_df.to_csv(
    CSV_OUTPUT,
    index=False,
    encoding="utf-8-sig"
)

with open(JSON_OUTPUT, "w", encoding="utf-8") as file:

    json.dump(
        summary,
        file,
        ensure_ascii=False,
        indent=4
    )


# ==================================================
# 16. DISPLAY RESULTS
# ==================================================

print("\nMESSAGE INFORMATION ANALYSIS V5.4\n")

print(
    json.dumps(
        summary,
        ensure_ascii=False,
        indent=4
    )
)

print("\nReports saved:")
print(CSV_OUTPUT)
print(JSON_OUTPUT)
