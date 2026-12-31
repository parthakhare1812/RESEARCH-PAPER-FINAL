
import time
import re
import requests
import pandas as pd
from pathlib import Path

ROOT = Path("Dialogue_Summarization")

SOURCE = ROOT / "data" / "development_pool_15114.csv"
GOLD = ROOT / "data" / "gold_evaluation_150.csv"

OUTPUT = (
    ROOT / "silver_summaries" /
    "local_qwen_hindi_benchmark_05.csv"
)

MODEL = "qwen2.5:3b"
API_URL = "http://localhost:11434/api/generate"

if OUTPUT.exists():
    raise FileExistsError(
        f"Benchmark already exists: {OUTPUT}. "
        "Preserve it; do not overwrite."
    )

development = pd.read_csv(SOURCE)
gold = pd.read_csv(GOLD)

development["conversation_id"] = (
    development["conversation_id"].astype(str)
)
gold_ids = set(gold["conversation_id"].astype(str))

if set(development["conversation_id"]) & gold_ids:
    raise ValueError("Gold evaluation IDs found in development data.")

sample = development.sample(
    n=5,
    random_state=2026
).reset_index(drop=True)


def generate_summary(conversation):
    prompt = f"""
आप एक विशेषज्ञ हिंदी संवाद-सारांश लेखक हैं।

नीचे दिए गए Hinglish संवाद का सारांश सरल, स्वाभाविक और स्पष्ट हिंदी में लिखें।

अनिवार्य निर्देश:
1. पूरा सारांश देवनागरी लिपि में हिंदी में लिखें।
2. रोमन हिंदी या अंग्रेज़ी वाक्यों का प्रयोग न करें।
3. संवाद के मुख्य विषय और महत्वपूर्ण तथ्यों को सुरक्षित रखें।
4. महत्वपूर्ण निर्णय, योजनाएँ और परिणाम शामिल करें।
5. वक्ताओं की भूमिका और उनके संबंध सही रखें।
6. सुझाव और वास्तविक निर्णय के बीच अंतर बनाए रखें।
7. संवाद में मौजूद न होने वाली जानकारी न जोड़ें।
8. अपनी ओर से कोई अनुमान न लगाएँ।
9. अनावश्यक दोहराव से बचें।
10. लगभग 20-40 हिंदी शब्दों में सारांश लिखें।
11. केवल सारांश दें, कोई व्याख्या नहीं।

मूल Hinglish संवाद:

{conversation}

हिंदी सारांश:
"""

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": 150
        }
    }

    start = time.time()

    response = requests.post(
        API_URL,
        json=payload,
        timeout=(15, 900)
    )

    response.raise_for_status()

    result = response.json()
    summary = result.get("response", "").strip()

    if not summary:
        raise ValueError("Model returned an empty summary.")

    elapsed = round(time.time() - start, 2)

    has_devanagari = bool(
        re.search(r"[\u0900-\u097F]", summary)
    )

    has_latin = bool(
        re.search(r"[A-Za-z]", summary)
    )

    return summary, elapsed, result, has_devanagari, has_latin


results = []

print("Hindi benchmark started.")
print("Model:", MODEL)
print("Conversations:", len(sample))

for index, row in sample.iterrows():

    print(f"\nProcessing {index + 1}/5")

    try:
        summary, elapsed, result, devanagari, latin = (
            generate_summary(row["conversation"])
        )

        record = {
            "conversation_id": row["conversation_id"],
            "conversation": row["conversation"],
            "generated_summary": summary,
            "generator_model": MODEL,
            "prompt_version": "hindi_v1",
            "generation_status": "SUCCESS",
            "generation_time_seconds": elapsed,
            "output_tokens": result.get("eval_count", 0),
            "word_count": len(summary.split()),
            "has_devanagari": devanagari,
            "has_latin": latin,
            "quality_flag": "PENDING_HUMAN_REVIEW"
        }

        print("Time:", elapsed, "seconds")
        print("Devanagari detected:", devanagari)
        print("Latin characters detected:", latin)

    except Exception as error:

        print("ERROR:", error)

        record = {
            "conversation_id": row["conversation_id"],
            "conversation": row["conversation"],
            "generated_summary": "",
            "generator_model": MODEL,
            "prompt_version": "hindi_v1",
            "generation_status": "FAILED",
            "generation_time_seconds": None,
            "output_tokens": 0,
            "word_count": 0,
            "has_devanagari": False,
            "has_latin": False,
            "quality_flag": "GENERATION_FAILED"
        }

    results.append(record)

    pd.DataFrame(results).to_csv(
        OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )

print("\n========== HINDI BENCHMARK REPORT ==========")

df = pd.DataFrame(results)

print("Total:", len(df))
print("Successful:", (df["generation_status"] == "SUCCESS").sum())
print("Failed:", (df["generation_status"] == "FAILED").sum())
print("Devanagari summaries:", df["has_devanagari"].sum())
print("Latin-containing summaries:", df["has_latin"].sum())

successful = df[df["generation_status"] == "SUCCESS"]

if not successful.empty:
    print(
        "Average generation time:",
        round(successful["generation_time_seconds"].mean(), 2),
        "seconds"
    )

print("Saved:", OUTPUT)
