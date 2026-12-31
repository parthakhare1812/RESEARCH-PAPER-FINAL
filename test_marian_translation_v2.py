
import torch
import pandas as pd
import re
import time
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "Helsinki-NLP/opus-mt-en-hi"

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR / "Dialogue_Summarization"

INPUT_FILE = (
    PROJECT_DIR
    / "silver_summaries"
    / "marian_translation_benchmark.csv"
)

OUTPUT_FILE = (
    PROJECT_DIR
    / "silver_summaries"
    / "marian_translation_benchmark_v2.csv"
)


def is_devanagari(text):
    return bool(re.search(r"[\u0900-\u097F]", text or ""))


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
            max_new_tokens=120,
            num_beams=4,
            early_stopping=True
        )

    return tokenizer.decode(
        output[0],
        skip_special_tokens=True
    ).strip()


def main():
    print("=" * 65)
    print("MARIANMT BENCHMARK V2 - SHORT SENTENCE TRANSLATION")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)

    if "english" not in df.columns:
        raise ValueError("The input CSV does not contain an english column.")

    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Loading model...")
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        weights_only=False
    )

    model.to("cpu")
    model.eval()

    print("Model loaded successfully.")

    results = []

    for index, row in df.iterrows():
        original = str(row["english"])

        print(f"\n[{index + 1}/{len(df)}] Translating sample")

        start = time.time()

        try:
            # V1: Translate the complete summary
            full_translation = translate(
                original,
                tokenizer,
                model
            )

            # V2: Translate shorter sentences independently
            sentences = re.split(
                r"(?<=[.!?])\s+",
                original.strip()
            )

            translated_parts = []

            for sentence in sentences:
                sentence = sentence.strip()

                if sentence:
                    translated_parts.append(
                        translate(sentence, tokenizer, model)
                    )

            short_translation = " ".join(translated_parts)

            elapsed = round(time.time() - start, 2)

            result = {
                "english": original,
                "v1_full_translation": full_translation,
                "v2_short_translation": short_translation,
                "v1_devanagari": is_devanagari(full_translation),
                "v2_devanagari": is_devanagari(short_translation),
                "v1_words": len(full_translation.split()),
                "v2_words": len(short_translation.split()),
                "translation_time_seconds": elapsed,
                "error": ""
            }

            print("\nENGLISH:")
            print(original)

            print("\nV1 FULL TRANSLATION:")
            print(full_translation)

            print("\nV2 SHORT SENTENCE TRANSLATION:")
            print(short_translation)

            print("\nTime:", elapsed, "seconds")

        except Exception as exc:
            print("ERROR:", str(exc))

            result = {
                "english": original,
                "v1_full_translation": "",
                "v2_short_translation": "",
                "v1_devanagari": False,
                "v2_devanagari": False,
                "v1_words": 0,
                "v2_words": 0,
                "translation_time_seconds": 0,
                "error": str(exc)
            }

        results.append(result)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(results).to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    successful = [r for r in results if not r["error"]]

    print("\n" + "=" * 65)
    print("BENCHMARK V2 SUMMARY")
    print("=" * 65)

    print("Total samples:", len(results))
    print("Successful:", len(successful))

    print(
        "V1 Devanagari:",
        sum(r["v1_devanagari"] for r in successful)
    )

    print(
        "V2 Devanagari:",
        sum(r["v2_devanagari"] for r in successful)
    )

    print("Output:", OUTPUT_FILE)
    print("\nBenchmark completed.")


if __name__ == "__main__":
    main()
