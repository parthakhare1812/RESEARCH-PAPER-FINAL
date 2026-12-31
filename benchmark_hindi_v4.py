
import requests
import pandas as pd
import re
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent / "Dialogue_Summarization"

INPUT_FILE = BASE_DIR / "data" / "development_pool_15114.csv"
OUTPUT_FILE = BASE_DIR / "silver_summaries" / "local_hindi_benchmark_v4.csv"

MODEL = "qwen2.5:3b"
OLLAMA_URL = "http://localhost:11434/api/chat"


def generate(prompt, system_prompt, max_tokens):
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ],
        "stream": False,
        "keep_alive": "1m",
        "options": {
            "temperature": 0,
            "num_predict": max_tokens,
            "num_ctx": 4096
        }
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=300
    )

    response.raise_for_status()

    return response.json()["message"]["content"].strip()


def is_devanagari(text):
    return bool(re.search(r"[\u0900-\u097F]", text or ""))


def main():
    print("Loading development dataset...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}\n"
            "Check whether Dialogue_Summarization/data exists."
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = {"conversation_id", "conversation"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"Missing required columns: {required_columns - set(df.columns)}"
        )

    sample = (
        df.sample(n=5, random_state=2026)
        .reset_index(drop=True)
    )

    results = []

    english_system = (
        "You are a professional dialogue summarization system. "
        "Summarize the complete conversation in concise, factual English. "
        "Include the main topic, important facts, decisions and outcome. "
        "Do not copy dialogue turns. Do not invent information. "
        "Use only information explicitly present in the conversation. "
        "Return only the summary."
    )

    hindi_system = (
        "You are a professional Hindi translator. "
        "Translate the supplied English summary into natural, fluent Hindi "
        "written entirely in Devanagari script. "
        "Preserve its exact meaning and facts. "
        "Do not add information, explanations or examples. "
        "Avoid Roman Hindi and unnecessary English words. "
        "Return only the Hindi translation."
    )

    for index, row in sample.iterrows():
        conversation_id = row["conversation_id"]
        conversation = str(row["conversation"])

        print(f"\nProcessing conversation {index + 1}/5")

        english_summary = ""
        hindi_summary = ""
        error = ""

        start = time.time()

        try:
            english_summary = generate(
                prompt=(
                    "Summarize this conversation:\n\n"
                    + conversation
                ),
                system_prompt=english_system,
                max_tokens=100
            )

            hindi_summary = generate(
                prompt=(
                    "Translate this summary into Hindi:\n\n"
                    + english_summary
                ),
                system_prompt=hindi_system,
                max_tokens=120
            )

        except Exception as exc:
            error = str(exc)
            print("ERROR:", error)

        elapsed = round(time.time() - start, 2)

        print("Devanagari:", is_devanagari(hindi_summary))
        print("Time:", elapsed, "seconds")

        results.append({
            "conversation_id": conversation_id,
            "conversation": conversation,
            "english_summary": english_summary,
            "hindi_summary": hindi_summary,
            "has_devanagari": is_devanagari(hindi_summary),
            "english_words": len(english_summary.split()),
            "hindi_words": len(hindi_summary.split()),
            "generation_time_seconds": elapsed,
            "error": error
        })

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(results).to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    successful = [r for r in results if not r["error"]]

    print("\n" + "=" * 50)
    print("BENCHMARK COMPLETED")
    print("=" * 50)
    print("Output:", OUTPUT_FILE)
    print("Successful:", len(successful), "/ 5")
    print(
        "Hindi Devanagari:",
        sum(r["has_devanagari"] for r in successful),
        "/",
        len(successful)
    )


if __name__ == "__main__":
    main()
