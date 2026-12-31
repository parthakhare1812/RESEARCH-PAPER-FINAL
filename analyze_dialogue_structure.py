
import pandas as pd
import re
import json
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent / "Dialogue_Summarization"

INPUT_FILE = BASE_DIR / "data" / "train_conversations.csv"
OUTPUT_DIR = BASE_DIR / "analysis"

OUTPUT_JSON = OUTPUT_DIR / "dialogue_structure_analysis.json"
OUTPUT_CSV = OUTPUT_DIR / "message_level_analysis.csv"


def extract_messages(conversation):
    pattern = r"(?im)^\s*(User|Assistant)\s*:\s*(.*?)(?=^\s*(?:User|Assistant)\s*:|\Z)"

    matches = re.findall(pattern, str(conversation), re.DOTALL)

    messages = []

    for speaker, text in matches:
        text = text.strip()

        if text:
            messages.append({
                "speaker": speaker.capitalize(),
                "text": text
            })

    return messages


def count_scripts(text):
    devanagari = len(re.findall(r"[\u0900-\u097F]", text))
    latin = len(re.findall(r"[A-Za-z]", text))

    return devanagari, latin


def count_code_switching(text):
    tokens = re.findall(
        r"[\u0900-\u097F]+|[A-Za-z]+(?:'[A-Za-z]+)?",
        text
    )

    script_types = []

    for token in tokens:
        if re.search(r"[\u0900-\u097F]", token):
            script_types.append("Hindi")
        elif re.search(r"[A-Za-z]", token):
            script_types.append("English")

    switches = sum(
        script_types[i] != script_types[i - 1]
        for i in range(1, len(script_types))
    )

    return switches, len(tokens)


def analyze_message_structure(df):
    records = []

    total_user_messages = 0
    total_assistant_messages = 0

    total_switches = 0
    total_tokens = 0

    user_lengths = []
    assistant_lengths = []

    question_count = 0
    messages_with_questions = 0

    for _, row in df.iterrows():
        conversation_id = row["conversation_id"]

        messages = extract_messages(row["conversation"])

        user_messages = [
            m for m in messages if m["speaker"] == "User"
        ]

        assistant_messages = [
            m for m in messages if m["speaker"] == "Assistant"
        ]

        total_user_messages += len(user_messages)
        total_assistant_messages += len(assistant_messages)

        for message_index, message in enumerate(messages):
            text = message["text"]

            words = len(text.split())
            devanagari, latin = count_scripts(text)

            switches, tokens = count_code_switching(text)

            total_switches += switches
            total_tokens += tokens

            has_question = "?" in text or "？" in text

            if has_question:
                messages_with_questions += 1
                question_count += text.count("?") + text.count("？")

            if message["speaker"] == "User":
                user_lengths.append(words)
            else:
                assistant_lengths.append(words)

            records.append({
                "conversation_id": conversation_id,
                "message_index": message_index + 1,
                "speaker": message["speaker"],
                "word_count": words,
                "character_count": len(text),
                "devanagari_characters": devanagari,
                "latin_characters": latin,
                "code_switches": switches,
                "has_question": has_question,
                "message_text": text
            })

    message_df = pd.DataFrame(records)

    statistics = {
        "total_conversations": len(df),
        "total_messages": len(records),
        "total_user_messages": total_user_messages,
        "total_assistant_messages": total_assistant_messages,
        "average_user_message_words": round(
            sum(user_lengths) / max(len(user_lengths), 1), 2
        ),
        "average_assistant_message_words": round(
            sum(assistant_lengths) / max(len(assistant_lengths), 1), 2
        ),
        "total_question_marks": question_count,
        "messages_with_questions": messages_with_questions,
        "average_code_switches_per_message": round(
            message_df["code_switches"].mean(), 2
        ),
        "average_code_switches_per_conversation": round(
            total_switches / max(len(df), 1), 2
        ),
        "overall_code_switch_rate": round(
            total_switches / max(total_tokens, 1), 4
        )
    }

    return statistics, message_df


def analyze_conversation_positions(message_df):
    print("\nMESSAGE POSITION ANALYSIS")

    position_stats = (
        message_df.groupby(["message_index", "speaker"])
        ["word_count"]
        .agg(["mean", "median", "count"])
        .round(2)
    )

    print(position_stats.to_string())

    print("\nQUESTION DISTRIBUTION BY SPEAKER")

    question_stats = (
        message_df.groupby("speaker")["has_question"]
        .agg(["sum", "count", "mean"])
        .round(3)
    )

    print(question_stats.to_string())

    return position_stats


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("DIALOGUE STRUCTURE ANALYSIS")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    df["conversation"] = (
        df["conversation"].fillna("").astype(str)
    )

    print("Training conversations:", len(df))

    statistics, message_df = analyze_message_structure(df)

    print("\n" + "=" * 65)
    print("MESSAGE STRUCTURE STATISTICS")
    print("=" * 65)

    for key, value in statistics.items():
        print(f"{key}: {value}")

    analyze_conversation_positions(message_df)

    message_df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
        json.dump(
            statistics,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 65)
    print("ANALYSIS COMPLETED")
    print("=" * 65)

    print("JSON report:", OUTPUT_JSON)
    print("Message analysis:", OUTPUT_CSV)


if __name__ == "__main__":
    main()
