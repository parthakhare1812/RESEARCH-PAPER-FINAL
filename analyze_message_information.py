
import pandas as pd
import re
import json
from pathlib import Path
from collections import Counter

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

FEATURES = {
    "question": [
        r"\?", r"？", r"\bwhy\b", r"\bwhat\b",
        r"\bwhen\b", r"\bwhere\b", r"\bhow\b",
        r"\bwho\b", r"\bwhich\b",
        r"क्या", r"क्यों", r"कब", r"कहाँ",
        r"कैसे", r"कौन", r"कितना"
    ],

    "answer_like": [
        r"\bbecause\b", r"\bthe reason\b",
        r"\bactually\b", r"\banswer\b",
        r"\bisliye\b", r"\bkyunki\b",
        r"क्योंकि", r"इसलिए", r"दरअसल",
        r"जवाब", r"मतलब"
    ],

    "negation": [
        r"\bnot\b", r"\bnever\b", r"\bno\b",
        r"\bdon't\b", r"\bdoesn't\b",
        r"\bcannot\b", r"\bcan't\b",
        r"नहीं", r"मत", r"ना"
    ],

    "decision_commitment": [
        r"\bdecided\b", r"\bdecide\b",
        r"\bconfirmed\b", r"\bconfirm\b",
        r"\bwill do\b", r"\bgoing to\b",
        r"\blet's\b", r"\bplan\b",
        r"तय किया", r"फैसला", r"निर्णय",
        r"करेंगे", r"करूँगा", r"करूंगा",
        r"कर दूँगा", r"कर दूंगा",
        r"चलो", r"प्लान"
    ],

    "disagreement": [
        r"\bdisagree\b", r"\bwrong\b",
        r"\bbut\b", r"\bhowever\b",
        r"\bnot agree\b", r"\bnever mind\b",
        r"गलत", r"असहमत", r"लेकिन",
        r"मगर", r"परंतु", r"नहीं मानता",
        r"ऐसा नहीं"
    ]
}

DATE_PATTERN = re.compile(
    r"\b\d{1,2}[-/]\d{1,2}(?:[-/]\d{2,4})?\b"
    r"|\b\d{4}-\d{1,2}-\d{1,2}\b"
    r"|\b(?:today|tomorrow|yesterday|"
    r"monday|tuesday|wednesday|thursday|"
    r"friday|saturday|sunday)\b"
    r"|आज|कल|परसों|सोमवार|मंगलवार|बुधवार|"
    r"गुरुवार|शुक्रवार|शनिवार|रविवार",
    re.IGNORECASE
)

TIME_PATTERN = re.compile(
    r"\b\d{1,2}[:.]\d{2}\s*(?:am|pm)?\b"
    r"|\b\d{1,2}\s*(?:am|pm)\b"
    r"|\b(?:morning|afternoon|evening|night)\b"
    r"|सुबह|दोपहर|शाम|रात",
    re.IGNORECASE
)

QUANTITY_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\s*"
    r"(?:kg|g|km|m|cm|hours?|hrs?|minutes?|mins?|"
    r"days?|weeks?|months?|years?|rupees?|rs\.?|"
    r"percent|%)\b",
    re.IGNORECASE
)

def extract_messages(conversation):
    return re.findall(
        r"(User|Assistant):\s*(.*?)(?=\n(?:User|Assistant):|$)",
        str(conversation),
        flags=re.DOTALL
    )

def count_matches(text, patterns):
    return sum(
        len(re.findall(pattern, text, flags=re.IGNORECASE))
        for pattern in patterns
    )

records = []

for _, row in df.iterrows():
    messages = extract_messages(row["conversation"])

    for position, (speaker, message) in enumerate(messages, start=1):
        message = message.strip()

        if not message:
            continue

        features = {
            name: count_matches(message, patterns)
            for name, patterns in FEATURES.items()
        }

        features["date"] = int(bool(DATE_PATTERN.search(message)))
        features["time"] = int(bool(TIME_PATTERN.search(message)))
        features["quantity"] = int(bool(QUANTITY_PATTERN.search(message)))

        records.append({
            "conversation_id": row["conversation_id"],
            "message_position": position,
            "speaker": speaker,
            "message": message,
            "word_count": len(message.split()),
            **features
        })

messages_df = pd.DataFrame(records)

feature_names = list(FEATURES.keys()) + [
    "date", "time", "quantity"
]

summary = {
    "total_conversations": int(df.shape[0]),
    "total_messages": int(len(messages_df)),
    "average_messages_per_conversation": round(
        len(messages_df) / len(df), 2
    ),
    "overall_features": {},
    "speaker_features": {}
}

for feature in feature_names:
    summary["overall_features"][feature] = {
        "messages_detected": int(
            (messages_df[feature] > 0).sum()
        ),
        "percentage_of_messages": round(
            (messages_df[feature] > 0).mean() * 100, 2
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
        "features": {
            feature: {
                "messages_detected": int(
                    (speaker_df[feature] > 0).sum()
                ),
                "percentage": round(
                    (speaker_df[feature] > 0).mean() * 100, 2
                )
            }
            for feature in feature_names
        }
    }

messages_df.to_csv(
    OUTPUT_DIR / "message_information_features.csv",
    index=False,
    encoding="utf-8-sig"
)

with open(
    OUTPUT_DIR / "message_information_analysis.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, ensure_ascii=False, indent=4)

print("\nMESSAGE-LEVEL INFORMATION ANALYSIS\n")
print(json.dumps(summary, ensure_ascii=False, indent=4))

print("\nReports saved:")
print(OUTPUT_DIR / "message_information_analysis.json")
print(OUTPUT_DIR / "message_information_features.csv")
