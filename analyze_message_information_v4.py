
import pandas as pd
import re
import json
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

CURRENT_DIR = Path(__file__).resolve().parent

PROJECT_DIR = (
    CURRENT_DIR
    if (CURRENT_DIR / "data").exists()
    else CURRENT_DIR / "Dialogue_Summarization"
)

INPUT_FILE = PROJECT_DIR / "data" / "train_conversations.csv"
OUTPUT_DIR = PROJECT_DIR / "analysis"

OUTPUT_DIR.mkdir(exist_ok=True)

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

# --------------------------------------------------
# 2. LINGUISTIC FEATURE PATTERNS
# --------------------------------------------------

FEATURES = {

    "question": [
        r"\?",
        r"？",
        r"\bwhy\b",
        r"\bwhat\b",
        r"\bwhen\b",
        r"\bwhere\b",
        r"\bhow\b",
        r"\bwho\b",
        r"\bwhich\b",
        r"क्या",
        r"क्यों",
        r"कब",
        r"कहाँ",
        r"कैसे",
        r"कौन",
        r"कितना"
    ],

    "negation_indicator": [
        r"\bnot\b",
        r"\bnever\b",
        r"\bno\b",
        r"\bdon't\b",
        r"\bdoesn't\b",
        r"\bdidn't\b",
        r"\bcannot\b",
        r"\bcan't\b",
        r"\bwon't\b",
        r"नहीं",
        r"नही",
        r"मत"
    ],

    "proposal_indicator": [
        r"\blet's\b",
        r"\bhow about\b",
        r"\bwhat if\b",
        r"\bwe could\b",
        r"\bshould we\b",
        r"\bi suggest\b",
        r"\bi recommend\b",
        r"सुझाव",
        r"क्यों न",
        r"चलें",
        r"करना चाहिए",
        r"करें"
    ],

    "tentative_future_indicator": [
        r"\bmight\b",
        r"\bmay\b",
        r"\bprobably\b",
        r"\bpossibly\b",
        r"\bthinking of\b",
        r"\bconsidering\b",
        r"शायद",
        r"सोच रहा हूँ",
        r"सोच रही हूँ",
        r"सोच रहे हैं",
        r"विचार कर रहा",
        r"विचार कर रही"
    ],

    "definite_future_indicator": [
        r"\bgoing to\b",
        r"\bplanning to\b",
        r"\bplan to\b",
        r"\bintend to\b",
        r"\bi will\b",
        r"\bi'll\b",
        r"\bwe will\b",
        r"\bwe'll\b",
        r"करने वाला हूँ",
        r"करने वाली हूँ",
        r"करने वाले हैं",
        r"करूँगा",
        r"करूंगा",
        r"करूँगी",
        r"करूंगी",
        r"करेंगे"
    ],

    "explicit_promise_indicator": [
        r"\bi promise\b",
        r"\bi guarantee\b",
        r"\bi swear\b",
        r"\bpromise you\b",
        r"मैं वादा करता हूँ",
        r"मैं वादा करती हूँ",
        r"वादा करता हूँ",
        r"वादा करती हूँ",
        r"मैं कसम खाता हूँ",
        r"मैं कसम खाती हूँ"
    ]
}

# --------------------------------------------------
# 3. TEMPORAL FEATURES
# --------------------------------------------------

WEEKDAY_PATTERN = re.compile(
    r"\b(?:monday|tuesday|wednesday|thursday|"
    r"friday|saturday|sunday)\b"
    r"|(?<!\w)(?:सोमवार|मंगलवार|बुधवार|गुरुवार|"
    r"शुक्रवार|शनिवार|रविवार)(?!\w)",
    re.IGNORECASE
)

RELATIVE_DAY_PATTERN = re.compile(
    r"\b(?:today|tomorrow|yesterday|"
    r"day after tomorrow)\b"
    r"|(?<!\w)(?:आज|कल|परसों)(?!\w)",
    re.IGNORECASE
)

NUMERIC_DATE_PATTERN = re.compile(
    r"\b\d{4}-\d{1,2}-\d{1,2}\b"
    r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b"
    r"|\b\d{1,2}-\d{1,2}-\d{2,4}\b"
)

CLOCK_TIME_PATTERN = re.compile(
    r"\b\d{1,2}:\d{2}\s*(?:am|pm)?\b"
    r"|\b\d{1,2}\s*(?:am|pm)\b",
    re.IGNORECASE
)

TIME_OF_DAY_PATTERN = re.compile(
    r"\b(?:morning|afternoon|evening|night|noon|midnight)\b"
    r"|(?<!\w)(?:सुबह|दोपहर|शाम|रात|मध्यरात्रि)(?!\w)",
    re.IGNORECASE
)

# --------------------------------------------------
# 4. NUMERICAL FEATURES
# --------------------------------------------------

NUMERIC_RANGE_PATTERN = re.compile(
    r"(?<!\w)\d+(?:\.\d+)?\s*[-–]\s*"
    r"\d+(?:\.\d+)?(?!\w)"
)

QUANTITY_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\s*"
    r"(?:kg|g|km|m|cm|mm|hours?|hrs?|minutes?|mins?|"
    r"seconds?|days?|weeks?|months?|years?|"
    r"rupees?|rs\.?|percent|%)\b",
    re.IGNORECASE
)

# --------------------------------------------------
# 5. MESSAGE EXTRACTION
# --------------------------------------------------

def extract_messages(conversation):

    return re.findall(
        r"(User|Assistant):\s*(.*?)(?=\n(?:User|Assistant):|$)",
        str(conversation),
        flags=re.DOTALL
    )


def detect_pattern(text, patterns):

    return int(
        any(
            re.search(pattern, text, flags=re.IGNORECASE)
            for pattern in patterns
        )
    )


def detect_features(text):

    features = {
        name: detect_pattern(text, patterns)
        for name, patterns in FEATURES.items()
    }

    features["weekday_reference"] = int(
        bool(WEEKDAY_PATTERN.search(text))
    )

    features["relative_day_reference"] = int(
        bool(RELATIVE_DAY_PATTERN.search(text))
    )

    features["numeric_date_reference"] = int(
        bool(NUMERIC_DATE_PATTERN.search(text))
    )

    features["clock_time_reference"] = int(
        bool(CLOCK_TIME_PATTERN.search(text))
    )

    features["time_of_day_reference"] = int(
        bool(TIME_OF_DAY_PATTERN.search(text))
    )

    features["quantity_reference"] = int(
        bool(QUANTITY_PATTERN.search(text))
    )

    features["numeric_range_reference"] = int(
        bool(NUMERIC_RANGE_PATTERN.search(text))
    )

    return features


# --------------------------------------------------
# 6. PROCESS ALL CONVERSATIONS
# --------------------------------------------------

records = []

for _, row in df.iterrows():

    messages = extract_messages(row["conversation"])

    for position, (speaker, message) in enumerate(
        messages, start=1
    ):

        message = message.strip()

        if not message:
            continue

        features = detect_features(message)

        records.append({
            "conversation_id": row["conversation_id"],
            "message_position": position,
            "speaker": speaker,
            "message": message,
            "word_count": len(message.split()),
            **features
        })

messages_df = pd.DataFrame(records)

FEATURE_NAMES = list(FEATURES.keys()) + [
    "weekday_reference",
    "relative_day_reference",
    "numeric_date_reference",
    "clock_time_reference",
    "time_of_day_reference",
    "quantity_reference",
    "numeric_range_reference"
]

# --------------------------------------------------
# 7. GROUP FEATURES
# --------------------------------------------------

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

# --------------------------------------------------
# 8. STATISTICAL SUMMARY
# --------------------------------------------------

summary = {
    "total_conversations": int(len(df)),
    "total_messages": int(len(messages_df)),
    "average_messages_per_conversation": round(
        len(messages_df) / len(df), 2
    ),
    "overall_features": {},
    "feature_groups": {},
    "speaker_features": {}
}

for feature in FEATURE_NAMES:

    detected = int(
        (messages_df[feature] == 1).sum()
    )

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

for speaker in ["User", "Assistant"]:

    speaker_df = messages_df[
        messages_df["speaker"] == speaker
    ]

    summary["speaker_features"][speaker] = {
        "total_messages": int(len(speaker_df)),
        "average_words": round(
            speaker_df["word_count"].mean(), 2
        ),
        "features": {}
    }

    for feature in FEATURE_NAMES:

        detected = int(
            (speaker_df[feature] == 1).sum()
        )

        summary["speaker_features"][speaker][
            "features"
        ][feature] = {
            "messages_detected": detected,
            "percentage": round(
                detected / len(speaker_df) * 100, 2
            )
        }

# --------------------------------------------------
# 9. SAVE OUTPUTS
# --------------------------------------------------

csv_path = OUTPUT_DIR / "message_information_features_v4.csv"

json_path = OUTPUT_DIR / "message_information_analysis_v4.json"

messages_df.to_csv(
    csv_path,
    index=False,
    encoding="utf-8-sig"
)

with open(json_path, "w", encoding="utf-8") as file:

    json.dump(
        summary,
        file,
        ensure_ascii=False,
        indent=4
    )

print("\nMESSAGE INFORMATION ANALYSIS V4\n")

print(json.dumps(
    summary,
    ensure_ascii=False,
    indent=4
))

print("\nReports saved:")
print(csv_path)
print(json_path)
