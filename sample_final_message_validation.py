
import pandas as pd
import re
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent

PROJECT_DIR = (
    CURRENT_DIR
    if (CURRENT_DIR / "data").exists()
    else CURRENT_DIR / "Dialogue_Summarization"
)

INPUT_FILE = PROJECT_DIR / "data" / "train_conversations.csv"
OUTPUT_DIR = PROJECT_DIR / "analysis"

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

def extract_messages(conversation):
    return [
        (speaker, text.strip())
        for speaker, text in re.findall(
            r"(User|Assistant):\s*(.*?)(?=\n(?:User|Assistant):|$)",
            str(conversation),
            flags=re.DOTALL
        )
    ]

def detect_categories(text):
    text = text.lower()
    return [
        category
        for category, keywords in patterns.items()
        if any(word.lower() in text for word in keywords)
    ]

df["messages"] = df["conversation"].apply(extract_messages)

records = []

for _, row in df.iterrows():
    messages = row["messages"]

    assistant_messages = [
        (i, text)
        for i, (speaker, text) in enumerate(messages)
        if speaker == "Assistant"
    ]

    if not assistant_messages:
        continue

    final_index, final_text = assistant_messages[-1]

    previous_user = next(
        (
            messages[i][1]
            for i in range(final_index - 1, -1, -1)
            if messages[i][0] == "User"
        ),
        ""
    )

    records.append({
        "conversation_id": row["conversation_id"],
        "previous_user_message": previous_user,
        "final_assistant_message": final_text,
        "categories": detect_categories(final_text)
    })

results = pd.DataFrame(records)

samples = []

for category in patterns:
    category_rows = results[
        results["categories"].apply(
            lambda values: category in values
        )
    ]

    selected = category_rows.sample(
        n=min(10, len(category_rows)),
        random_state=42
    ).copy()

    selected["sampled_category"] = category
    samples.append(selected)

output = pd.concat(samples, ignore_index=True)

output.drop(columns=["categories"]).to_csv(
    OUTPUT_DIR / "final_message_validation_sample.csv",
    index=False,
    encoding="utf-8-sig"
)

print("VALIDATION SAMPLE GENERATED")
print("Total examples:", len(output))
print("\nSamples per category:")
print(output["sampled_category"].value_counts())
print("\nSaved to:")
print(OUTPUT_DIR / "final_message_validation_sample.csv")
