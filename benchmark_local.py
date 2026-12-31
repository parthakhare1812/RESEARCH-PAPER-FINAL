
import time
import requests
import pandas as pd
from pathlib import Path

MODEL = "qwen2.5:3b"
API_URL = "http://localhost:11434/api/generate"

DATA_PATH = Path("Dialogue_Summarization/data/development_pool_15114.csv")
OUTPUT_PATH = Path("Dialogue_Summarization/silver_summaries/local_qwen_benchmark_05.csv")

df = pd.read_csv(DATA_PATH)

sample = df.sample(n=5, random_state=42).reset_index(drop=True)

def generate_summary(conversation):
    prompt = f"""
You are a careful dialogue summarization assistant.

Summarize the following Hinglish conversation in clear, natural English.

Rules:
1. Use only information explicitly stated in the conversation.
2. Preserve the main topic, important facts, decisions, and outcomes.
3. Do not invent details or make unsupported assumptions.
4. Do not add information from outside the conversation.
5. Avoid repeating the same information.
6. Write a concise summary of approximately 20-40 words.
7. Return only the summary.

CONVERSATION:
{conversation}

SUMMARY:
"""

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": 120
        }
    }

    start = time.time()
    response = requests.post(API_URL, json=payload, timeout=600)
    response.raise_for_status()
    result = response.json()
    elapsed = time.time() - start

    return (
        result["response"].strip(),
        round(elapsed, 2),
        result.get("eval_count", 0),
        result.get("eval_duration", 0)
    )

results = []

total_start = time.time()

for index, row in sample.iterrows():
    print(f"\nProcessing conversation {index + 1}/5...")

    try:
        summary, elapsed, tokens, eval_duration = generate_summary(
            row["conversation"]
        )

        word_count = len(summary.split())

        results.append({
            "conversation_id": row["conversation_id"],
            "conversation": row["conversation"],
            "generated_summary": summary,
            "generator_model": MODEL,
            "prompt_version": "local_benchmark_v1",
            "generation_time_seconds": elapsed,
            "output_tokens": tokens,
            "word_count": word_count,
            "generation_status": "SUCCESS"
        })

        print("Time:", elapsed, "seconds")
        print("Words:", word_count)

    except Exception as error:
        print("ERROR:", error)

        results.append({
            "conversation_id": row["conversation_id"],
            "conversation": row["conversation"],
            "generated_summary": "",
            "generator_model": MODEL,
            "prompt_version": "local_benchmark_v1",
            "generation_time_seconds": None,
            "output_tokens": None,
            "word_count": 0,
            "generation_status": "FAILED"
        })

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

result_df = pd.DataFrame(results)
result_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

total_time = time.time() - total_start

successful = result_df[
    result_df["generation_status"] == "SUCCESS"
]

print("\n========== BENCHMARK REPORT ==========")
print("Model:", MODEL)
print("Total conversations:", len(sample))
print("Successful:", len(successful))
print("Failed:", len(sample) - len(successful))

if not successful.empty:
    print(
        "Average generation time:",
        round(successful["generation_time_seconds"].mean(), 2),
        "seconds"
    )
    print(
        "Average summary words:",
        round(successful["word_count"].mean(), 2)
    )

print("Total elapsed time:", round(total_time, 2), "seconds")
print("Saved to:", OUTPUT_PATH)
