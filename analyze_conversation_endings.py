
import pandas as pd
import re
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent / "Dialogue_Summarization"

INPUT_FILE = BASE_DIR / "data" / "train_conversations.csv"
OUTPUT_DIR = BASE_DIR / "analysis"

OUTPUT_JSON = OUTPUT_DIR / "conversation_endings_analysis.json"
OUTPUT_CSV = OUTPUT_DIR / "conversation_position_samples.csv"


def extract_messages(text):
    pattern = (
        r"(?im)^\s*(User|Assistant)\s*:\s*"
        r"(.*?)(?=^\s*(?:User|Assistant)\s*:|\Z)"
    )

    matches = re.findall(pattern, str(text), re.DOTALL)

    return [
        {
            "speaker": speaker.capitalize(),
            "text": content.strip()
        }
        for speaker, content in matches
        if content.strip()
    ]


def word_count(text):
    return len(str(text).split())


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    records = []
    samples = []

    print("Analyzing conversation positions...")

    for _, row in df.iterrows():
        messages = extract_messages(row["conversation"])

        if len(messages) < 6:
            continue

        n = len(messages)

        positions = {
            "opening": messages[:4],
            "middle": messages[n // 2 - 2:n // 2 + 2],
            "ending": messages[-4:]
        }

        for position, selected in positions.items():
            combined_text = " ".join(
                message["text"] for message in selected
            )

            records.append({
                "conversation_id": row["conversation_id"],
                "position": position,
                "message_count": len(selected),
                "word_count": word_count(combined_text),
                "question_count": combined_text.count("?"),
                "contains_devanagari": bool(
                    re.search(r"[\u0900-\u097F]", combined_text)
                )
            })

        if len(samples) < 30:
            samples.append({
                "conversation_id": row["conversation_id"],
                "opening": "\n".join(
                    f'{m["speaker"]}: {m["text"]}'
                    for m in positions["opening"]
                ),
                "middle": "\n".join(
                    f'{m["speaker"]}: {m["text"]}'
                    for m in positions["middle"]
                ),
                "ending": "\n".join(
                    f'{m["speaker"]}: {m["text"]}'
                    for m in positions["ending"]
                )
            })

    result_df = pd.DataFrame(records)

    summary = {}

    for position in ["opening", "middle", "ending"]:
        subset = result_df[
            result_df["position"] == position
        ]

        summary[position] = {
            "conversations": len(subset),
            "average_words": round(
                subset["word_count"].mean(), 2
            ),
            "median_words": round(
                subset["word_count"].median(), 2
            ),
            "average_questions": round(
                subset["question_count"].mean(), 2
            ),
            "devanagari_percentage": round(
                subset["contains_devanagari"].mean() * 100, 2
            )
        }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    pd.DataFrame(samples).to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nCONVERSATION POSITION SUMMARY")

    for position, values in summary.items():
        print(f"\n{position.upper()}")

        for key, value in values.items():
            print(f"{key}: {value}")

    print("\nReports saved:")
    print(OUTPUT_JSON)
    print(OUTPUT_CSV)


if __name__ == "__main__":
    main()
