
import torch
import re
import time
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "Helsinki-NLP/opus-mt-en-hi"
DEVICE = "cpu"

TEST_SENTENCES = [
    "The conversation revolves around work-related issues. The user is unhappy with their workload and discusses learning new skills, including coding and data analysis.",

    "Two friends discuss their weekend plans. They consider watching a movie or travelling out of town but have not finalized their plans.",

    "The conversation is about a delayed food delivery. The customer orders pizza and a cold drink, waits for the delivery, and is happy when the food finally arrives.",

    "Two people discuss household responsibilities. After some disagreement, they agree to share the household work and prepare dinner together.",

    "Two friends discuss a boring cricket match. They disagree about the teams' performance but decide to continue watching until the match finishes."
]


def translate(text, tokenizer, model):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=256
    )

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=160,
            num_beams=4,
            early_stopping=True
        )

    translation = tokenizer.decode(
        output[0],
        skip_special_tokens=True
    ).strip()

    return translation


def is_devanagari(text):
    return bool(re.search(r"[\u0900-\u097F]", text or ""))


def main():
    print("=" * 60)
    print("MARIANMT ENGLISH TO HINDI TRANSLATION")
    print("=" * 60)

    print("PyTorch:", torch.__version__)
    print("Device:", DEVICE)

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Tokenizer loaded.")

    print("\nLoading translation model...")

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        weights_only=False
    )

    model.to(DEVICE)
    model.eval()

    print("Model loaded successfully.")

    results = []
    total_start = time.time()

    print("\nStarting translation benchmark...")

    for index, sentence in enumerate(TEST_SENTENCES, start=1):
        print(f"\nTranslating {index}/{len(TEST_SENTENCES)}")

        start = time.time()

        try:
            translation = translate(
                sentence,
                tokenizer,
                model
            )

            elapsed = round(time.time() - start, 2)
            devanagari = is_devanagari(translation)

            results.append({
                "english": sentence,
                "hindi": translation,
                "has_devanagari": devanagari,
                "time_seconds": elapsed,
                "error": ""
            })

            print("ENGLISH:", sentence)
            print("HINDI:", translation)
            print("Devanagari:", devanagari)
            print("Time:", elapsed, "seconds")

        except Exception as exc:
            print("ERROR:", str(exc))

            results.append({
                "english": sentence,
                "hindi": "",
                "has_devanagari": False,
                "time_seconds": 0,
                "error": str(exc)
            })

    total_time = round(time.time() - total_start, 2)

    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)

    successful = [r for r in results if not r["error"]]

    print("Total sentences:", len(TEST_SENTENCES))
    print("Successful translations:", len(successful))
    print(
        "Devanagari outputs:",
        sum(r["has_devanagari"] for r in successful),
        "/",
        len(successful)
    )
    print("Total time:", total_time, "seconds")

    import pandas as pd
    from pathlib import Path

    output_file = (
        Path(__file__).resolve().parent
        / "Dialogue_Summarization"
        / "silver_summaries"
        / "marian_translation_benchmark.csv"
    )

    output_file.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(results).to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nResults saved to:", output_file)
    print("Benchmark completed.")


if __name__ == "__main__":
    main()
