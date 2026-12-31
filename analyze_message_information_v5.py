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

CSV_OUTPUT = OUTPUT_DIR / "message_information_features_v5.csv"
JSON_OUTPUT = OUTPUT_DIR / "message_information_analysis_v5.json"

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {INPUT_FILE}")


# ==================================================
# 2. REGEX HELPERS AND LINGUISTIC PATTERNS
# ==================================================

FLAGS = re.IGNORECASE

def compile_many(patterns):
    return [re.compile(pattern, FLAGS) for pattern in patterns]


# These are observable linguistic indicators, not full semantic judgments.
# Context-dependent meanings must be checked during manual validation.

FEATURE_PATTERNS = {
    "question": compile_many([
        r"\?",
        r"？",
        r"\b(?:why|what|when|where|how|who|whom|whose|which)\b",
        r"\b(?:is|are|am|was|were|do|does|did|can|could|would|will|should|"
        r"have|has|had)\b.{0,45}\?",
        r"(?<!\w)(?:क्या|क्यों|कब|कहाँ|कहां|कैसे|कौन|किसे|किसका|कितना|"
        r"कितनी|कितने)(?!\w)"
    ]),

    "negation_indicator": compile_many([
        r"\b(?:not|never|no|none|nothing|neither|nor)\b",
        r"\b(?:don't|doesn't|didn't|isn't|aren't|wasn't|weren't|"
        r"haven't|hasn't|hadn't|can't|cannot|couldn't|wouldn't|"
        r"shouldn't|won't|mustn't)\b",
        r"(?<!\w)(?:नहीं|नही|मत)(?!\w)"
    ]),

    "proposal_indicator": compile_many([
        r"\blet['’]s\b",
        r"\bhow about\b",
        r"\bwhy don['’]t we\b",
        r"\bwhat if we\b",
        r"\bshall we\b",
        r"\bshould we\b",
        r"\bwe could\b",
        r"\bi suggest\b",
        r"\bi recommend\b",
        r"\byou could\b",
        r"\bwe should\b",
        r"(?<!\w)(?:सुझाव है|मेरा सुझाव|क्यों न|चलो|चलें|कर लेना चाहिए|"
        r"करना चाहिए)(?!\w)"
    ]),

    "tentative_future_indicator": compile_many([
        r"\b(?:might|may|could possibly)\s+(?:go|come|meet|visit|try|"
        r"do|make|take|call|travel|start|join|plan|work|study)\b",
        r"\b(?:thinking of|thinking about|considering)\s+"
        r"(?:going|coming|meeting|visiting|trying|doing|making|taking|"
        r"calling|travelling|traveling|starting|joining)\b",
        r"\b(?:maybe|perhaps|probably)\s+(?:we|i|you|they)\s+"
        r"(?:can|could|will|might|may)\b",
        r"(?<!\w)(?:शायद|हो सकता है|संभव है)(?!\w).{0,55}"
        r"(?:जाऊँ|जाऊं|जाएँ|जाएं|आऊँ|आऊं|मिलें|करें|करूँ|करूं|"
        r"शुरू करें|देखें)",
        r"(?<!\w)(?:सोच रहा हूँ|सोच रही हूँ|सोच रहे हैं|विचार कर रहा हूँ|"
        r"विचार कर रही हूँ)(?!\w).{0,55}"
        r"(?:जाने|आने|मिलने|करने|शुरू करने|देखने)"
    ]),

    "definite_future_indicator": compile_many([
        r"\b(?:i|we|you|they|he|she)\s+(?:will|shall)\s+"
        r"(?:go|come|meet|visit|try|do|make|take|call|travel|start|"
        r"join|send|finish|complete|study|work|talk|see|check|help)\b",
        r"\b(?:i['’]ll|we['’]ll|you['’]ll|they['’]ll)\s+"
        r"(?:go|come|meet|visit|try|do|make|take|call|travel|start|"
        r"join|send|finish|complete|study|work|talk|see|check|help)\b",
        r"\b(?:going to|planning to|plan to|intend to)\s+"
        r"(?:go|come|meet|visit|try|do|make|take|call|travel|start|"
        r"join|send|finish|complete|study|work|talk|see|check|help)\b",
        r"(?<!\w)(?:करूँगा|करूंगा|करूँगी|करूंगी|जाऊँगा|जाऊंगा|"
        r"जाऊँगी|जाऊंगी|आऊँगा|आऊंगा|आऊँगी|आऊंगी|मिलूँगा|मिलूंगा|"
        r"मिलूँगी|मिलूंगी|देखूँगा|देखूंगा|देखूँगी|देखूंगी|"
        r"भेजूँगा|भेजूंगा|बताऊँगा|बताऊंगा|करेंगे|जाएँगे|जाएंगे)(?!\w)"
    ]),

    "explicit_promise_indicator": compile_many([
        r"\bi promise(?: you)?\b",
        r"\bi give you my word\b",
        r"\bi pledge\b",
        r"\bi guarantee\b",
        r"(?<!\w)(?:मैं वादा करता हूँ|मैं वादा करती हूँ|"
        r"वादा करता हूँ|वादा करती हूँ|मैं वादा करता हूं|"
        r"मैं वादा करती हूं|मैं प्रतिज्ञा करता हूँ|"
        r"मैं प्रतिज्ञा करती हूँ)(?!\w)"
    ])
}


# ==================================================
# 3. TEMPORAL AND NUMERICAL PATTERNS
# ==================================================

WEEKDAY_PATTERN = re.compile(
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b"
    r"|(?<!\w)(?:सोमवार|मंगलवार|बुधवार|गुरुवार|शुक्रवार|शनिवार|रविवार)(?!\w)",
    FLAGS
)

# "कल" is retained as a candidate only. It can mean yesterday or tomorrow.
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

NUMERIC_RANGE_PATTERN = re.compile(
    r"(?<![\w.])\d+(?:\.\d+)?\s*[-–—]\s*"
    r"\d+(?:\.\d+)?(?![\w.])"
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
# 4. MESSAGE EXTRACTION
# ==================================================

MESSAGE_PATTERN = re.compile(
    r"(User|Assistant):\s*(.*?)(?=\n(?:User|Assistant):|$)",
    re.DOTALL
)


def extract_messages(conversation):
    return MESSAGE_PATTERN.findall(str(conversation))


def has_any(text, patterns):
    return int(any(pattern.search(text) for pattern in patterns))


def detect_features(message):
    features = {
        name: has_any(message, patterns)
        for name, patterns in FEATURE_PATTERNS.items()
    }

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

    # Explicit uncertainty flags: these are candidates for manual review.
    features["relative_day_ambiguous_candidate"] = int(
        bool(re.search(r"(?<!\w)कल(?!\w)", message))
    )
    features["time_of_day_night_candidate"] = int(
        bool(re.search(r"\bgame\s+night\b", message, flags=FLAGS))
    )

    return features


# ==================================================
# 5. PROCESS CONVERSATIONS AND KEEP LOCAL CONTEXT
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

records = []

for _, row in df.iterrows():
    messages = [
        (speaker, message.strip())
        for speaker, message in extract_messages(row["conversation"])
        if message.strip()
    ]

    for index, (speaker, message) in enumerate(messages):
        previous_message = messages[index - 1][1] if index > 0 else ""
        next_message = (
            messages[index + 1][1]
            if index + 1 < len(messages)
            else ""
        )

        features = detect_features(message)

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
# 6. FEATURE GROUPS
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
# 7. STATISTICAL SUMMARY
# ==================================================

summary = {
    "version": "V5",
    "input_file": str(INPUT_FILE),
    "total_conversations": int(len(df)),
    "total_messages": int(len(messages_df)),
    "average_messages_per_conversation": round(
        len(messages_df) / len(df), 2
    ),
    "interpretation_note": (
        "Regex outputs are candidate linguistic indicators, not "
        "validated semantic labels. Context columns are provided for "
        "manual review; the script does not infer conversational intent."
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
                round(detected / len(speaker_df) * 100, 2)
                if not speaker_df.empty else 0
            )
        }

    summary["speaker_features"][speaker] = speaker_summary


# ==================================================
# 8. SAVE OUTPUTS — V5 FILES ONLY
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

print("\nMESSAGE INFORMATION ANALYSIS V5\n")
print(json.dumps(summary, ensure_ascii=False, indent=4))

print("\nReports saved:")
print(CSV_OUTPUT)
print(JSON_OUTPUT)
