
import pandas as pd
import re
import json
from pathlib import Path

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
    raise FileNotFoundError(
        f"Dataset not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

patterns = {
    "goodbye": [
        "bye", "बाय", "अलविदा", "फिर मिलते हैं",
        "बाद में बात", "take care", "see you"
    ],
    "agreement": [
        "ठीक है", "बिल्कुल", "सहमत", "done",
        "पक्का", "डील", "चलो"
    ],
    "action_or_commitment": [
        "कर दूंगा", "कर दूँगा", "शुरू करेंगे",
        "करते हैं", "ऑर्डर कर", "बुकिंग",
        "मिलते हैं", "तैयार"
    ],
    "postponement_or_uncertainty": [
        "बाद में", "देखते हैं", "शायद",
        "पता नहीं", "कल", "इंतजार", "इंतज़ार"
    ]
}

def extract_last_assistant(conversation):
    messages = re.findall(
        r"(User|Assistant):\s*(.*?)(?=\n(?:User|Assistant):|$)",
        str(conversation),
        flags=re.DOTALL
    )

    assistant_messages = [
        text.strip()
        for speaker, text in messages
        if speaker == "Assistant"
    ]

    return assistant_messages[-1] if assistant_messages else ""

def detect_indicators(text):
    text_lower = text.lower()
    return [
        category
        for category, keywords in patterns.items()
        if any(keyword.lower() in text_lower for keyword in keywords)
    ]

df["final_assistant"] = df["conversation"].apply(
    extract_last_assistant
)

df["final_word_count"] = df["final_assistant"].apply(
    lambda text: len(text.split())
)

df["final_question_count"] = df["final_assistant"].apply(
    lambda text: text.count("?") + text.count("？")
)

df["indicators"] = df["final_assistant"].apply(
    detect_indicators
)

summary = {
    "total_conversations": len(df),
    "missing_final_assistant": int(
        (df["final_assistant"] == "").sum()
    ),
    "average_final_message_words": round(
        df["final_word_count"].mean(), 2
    ),
    "median_final_message_words": float(
        df["final_word_count"].median()
    ),
    "average_final_message_questions": round(
        df["final_question_count"].mean(), 3
    ),
    "indicator_counts": {
        category: int(
            df["indicators"].apply(
                lambda values: category in values
            ).sum()
        )
        for category in patterns
    }
}

df["indicator_categories"] = df["indicators"].apply(
    lambda values: ", ".join(values)
    if values else "none_detected"
)

df[
    [
        "conversation_id",
        "final_assistant",
        "final_word_count",
        "final_question_count",
        "indicator_categories"
    ]
].to_csv(
    OUTPUT_DIR / "final_assistant_messages.csv",
    index=False,
    encoding="utf-8-sig"
)

with open(
    OUTPUT_DIR / "final_assistant_analysis.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, ensure_ascii=False, indent=4)

print("\nFINAL ASSISTANT MESSAGE ANALYSIS\n")
print(json.dumps(summary, ensure_ascii=False, indent=4))

print("\nReports saved:")
print(OUTPUT_DIR / "final_assistant_analysis.json")
print(OUTPUT_DIR / "final_assistant_messages.csv")
