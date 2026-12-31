
import torch
import time
import re
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from IndicTransToolkit import IndicProcessor

MODEL_NAME = "ai4bharat/indictrans2-en-indic-dist-200M"

DEVICE = "cpu"
SOURCE_LANGUAGE = "eng_Latn"
TARGET_LANGUAGE = "hin_Deva"

TEST_SENTENCES = [
    "The conversation revolves around work-related issues. The user is unhappy with their workload and discusses learning new skills, including coding and data analysis.",

    "Two friends discuss their weekend plans. They consider watching a movie or travelling out of town but have not finalized their plans.",

    "The conversation is about a delayed food delivery. The customer orders pizza and a cold drink, waits for the delivery, and is happy when the food finally arrives.",

    "Two people discuss household responsibilities. After some disagreement, they agree to share the household work and prepare dinner together.",

    "Two friends discuss a boring cricket match. They disagree about the teams' performance but decide to continue watching until the match finishes."
]


def main():
    print("=" * 60)
    print("INDICTRANS2 ENGLISH TO HINDI TRANSLATION TEST")
    print("=" * 60)

    print("\nPyTorch:", torch.__version__)
    print("Device:", DEVICE)

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    )

    print("Tokenizer loaded.")

    print("\nLoading translation model...")

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )

    model.to(DEVICE)
    model.eval()

    print("Model loaded successfully.")

    processor = IndicProcessor(inference=True)

    print("\nStarting translation benchmark...\n")

    prepared_sentences = processor.preprocess_batch(
        TEST_SENTENCES,
        src_lang=SOURCE_LANGUAGE,
        tgt_lang=TARGET_LANGUAGE
    )

    inputs = tokenizer(
        prepared_sentences,
        truncation=True,
        padding="longest",
        max_length=256,
        return_tensors="pt"
    )

    start_time = time.time()

    with torch.inference_mode():
        generated_tokens = model.generate(
            **inputs,
            use_cache=False,
            min_length=0,
            max_length=256,
            num_beams=3,
            num_return_sequences=1
        )

    translations = tokenizer.batch_decode(
        generated_tokens,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True
    )

    translations = processor.postprocess_batch(
        translations,
        lang=TARGET_LANGUAGE
    )

    total_time = round(time.time() - start_time, 2)

    print("=" * 60)
    print("TRANSLATION RESULTS")
    print("=" * 60)

    devanagari_count = 0

    for index, (source, translated) in enumerate(
        zip(TEST_SENTENCES, translations), start=1
    ):
        has_devanagari = bool(
            re.search(r"[\u0900-\u097F]", translated)
        )

        if has_devanagari:
            devanagari_count += 1

        print(f"\nTEST {index}")
        print("-" * 60)
        print("ENGLISH:")
        print(source)
        print("\nHINDI:")
        print(translated)
        print("\nDevanagari detected:", has_devanagari)

    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)
    print("Total sentences:", len(TEST_SENTENCES))
    print("Devanagari outputs:", devanagari_count)
    print("Translation time:", total_time, "seconds")
    print("Device:", DEVICE)


if __name__ == "__main__":
    main()
