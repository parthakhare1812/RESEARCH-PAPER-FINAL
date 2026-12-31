
import os
import time
import requests
import pandas as pd

BASE_DIR = "Dialogue_Summarization"

INPUT_FILE = os.path.join(
    BASE_DIR, "data", "development_pool_15114.csv"
)

OUTPUT_FILE = os.path.join(
    BASE_DIR,
    "silver_summaries",
    "local_qwen3_hindi_benchmark_v3_05.csv"
)

MODEL = "hf.co/pankajpandey-dev/Qwen3-4B-Hindi-Instruct-v2-GGUF:Q4_K_M"
API_URL = "http://localhost:11434/api/chat"

if os.path.exists(OUTPUT_FILE):
    raise FileExistsError(
        f"Output already exists: {OUTPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

sample = df.sample(
    n=5,
    random_state=2026
).reset_index(drop=True)

system_prompt = """
आप एक विशेषज्ञ संवाद-सारांश लेखक हैं।

आपका कार्य हिंदी, अंग्रेज़ी और Hinglish में दिए गए
बहु-चरणीय संवाद को समझकर उसका सारांश स्वाभाविक
हिंदी (देवनागरी लिपि) में लिखना है।

नियम:
1. संवाद का अर्थ और संदर्भ पूरी तरह समझें।
2. मुख्य विषय, महत्वपूर्ण घटनाएँ, निर्णय और परिणाम शामिल करें।
3. केवल संवाद में उपलब्ध तथ्यों का उपयोग करें।
4. किसी भी जानकारी या घटना की कल्पना न करें।
5. संवाद की पंक्तियों को कॉपी न करें।
6. अनावश्यक विवरण और दोहराव हटाएँ।
7. सुझाव और अंतिम निर्णय के बीच अंतर बनाए रखें।
8. वक्ताओं की भूमिकाओं को सही रखें।
9. सरल, स्वाभाविक और व्याकरण की दृष्टि से सही हिंदी लिखें।
10. अनावश्यक अंग्रेज़ी शब्दों और Roman Hindi से बचें।

सारांश लगभग 20 से 40 हिंदी शब्दों का होना चाहिए।

केवल अंतिम सारांश दें।
कोई शीर्षक, भूमिका, व्याख्या या अतिरिक्त टिप्पणी न दें।
"""

results = []

print("Hindi benchmark V3 started.")
print("Model:", MODEL)
print("Conversations:", len(sample))

for index, row in sample.iterrows():

    conversation_id = row["conversation_id"]
    conversation = str(row["conversation"])

    print(f"\nProcessing {index + 1}/5")

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": (
                    "इस संवाद का सारांश लिखें:\n\n"
                    + conversation
                )
            }
        ],
        "think": False,
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_predict": 300,
            "num_ctx": 8192
        }
    }

    start_time = time.time()

    try:
        response = requests.post(
            API_URL,
            json=payload,
            timeout=600
        )

        response.raise_for_status()
        data = response.json()

        summary = data["message"]["content"].strip()

        elapsed = round(time.time() - start_time, 2)

        output_tokens = data.get(
            "eval_count", 0
        )

        devanagari = any(
            "\u0900" <= char <= "\u097F"
            for char in summary
        )

        has_latin = any(
            "a" <= char.lower() <= "z"
            for char in summary
        )

        results.append({
            "conversation_id": conversation_id,
            "conversation": conversation,
            "generated_summary": summary,
            "generator_model": MODEL,
            "prompt_version": "hindi_v3",
            "generation_status": "SUCCESS",
            "generation_time_seconds": elapsed,
            "output_tokens": output_tokens,
            "word_count": len(summary.split()),
            "has_devanagari": devanagari,
            "has_latin": has_latin,
            "quality_flag": "PENDING_HUMAN_REVIEW"
        })

        print("Time:", elapsed, "seconds")
        print("Output tokens:", output_tokens)

    except Exception as error:

        print("ERROR:", error)

        results.append({
            "conversation_id": conversation_id,
            "conversation": conversation,
            "generated_summary": "",
            "generator_model": MODEL,
            "prompt_version": "hindi_v3",
            "generation_status": "FAILED",
            "generation_time_seconds": None,
            "output_tokens": 0,
            "word_count": 0,
            "has_devanagari": False,
            "has_latin": False,
            "quality_flag": "FAILED"
        })

    pd.DataFrame(results).to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

successful = sum(
    r["generation_status"] == "SUCCESS"
    for r in results
)

print("\n========== HINDI V3 REPORT ==========")
print("Successful:", successful)
print("Failed:", len(results) - successful)
print(
    "Devanagari detected:",
    sum(r["has_devanagari"] for r in results)
)
print(
    "Latin-containing:",
    sum(r["has_latin"] for r in results)
)

if successful:
    times = [
        r["generation_time_seconds"]
        for r in results
        if r["generation_status"] == "SUCCESS"
    ]

    print(
        "Average generation time:",
        round(sum(times) / len(times), 2)
    )

print("Output:", OUTPUT_FILE)
