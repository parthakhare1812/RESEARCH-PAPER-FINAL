import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "Dialogue_Summarization" / "analysis"

VALIDATION_PATH = ANALYSIS / "v5_3_independent_proposal_reannotation_completed.csv"
V54_PATH = ANALYSIS / "message_information_features_v5_4.csv"
V551_PATH = ANALYSIS / "message_information_features_v5_5_1_pilot.csv"

OUTPUT_CSV = ANALYSIS / "message_information_features_v5_5_2_pilot.csv"
OUTPUT_JSON = ANALYSIS / "message_information_analysis_v5_5_2_pilot.json"


def norm(value):
    if pd.isna(value):
        return ""
    value = unicodedata.normalize("NFC", str(value)).lower()
    return re.sub(r"\s+", " ", value).strip()


def has(text, patterns):
    return any(re.search(p, text, flags=re.IGNORECASE) for p in patterns)


TRANSITIONS = [
    r"\bbest of luck\b", r"\bgood luck\b", r"\bbye\b",
    r"बाद में बात करते हैं", r"फिर बात करते हैं",
    r"आराम कर ले", r"आराम करो", r"शुभकामनाएं"
]

QUESTION_ONLY = [
    r"^क्या हमें\s", r"^चलो यार[, ]+तेरा फोन कैसा है"
]

COMMITMENTS = [
    r"मैं\s+(?:कल\s+)?(?:बात|मिल|ढूंढ|देख|कर|पता)\w*",
    r"मैं\s*(?:कल\s*)?(?:उनसे|चाचा जी से).{0,35}(?:बात|मिलकर|पता)",
    r"मैं तुम्हारी राह देख रहा हूँ"
]

ACCEPTANCE = [
    r"^(?:हाँ|हां|okay|ok|ठीक है|बिल्कुल)",
    r"तुम कहो तो चलते हैं", r"तुम्हारी बात सही है",
    r"मैं भी देखना चाहता हूँ", r"चलते हैं तुम्हारे",
    r"चलो वह दूसरी शॉप में"
]

PROPOSALS = [
    r"चलो\s*(?:अब\s*)?शुरू करें",
    r"चलो\s*(?:कोई\s*)?और तरीका निकालते हैं",
    r"चलो\s*(?:फिर\s*)?(?:bookings|booking|बुकिंग)",
    r"चलो\s*(?:कोई बात नहीं,\s*)?(?:कॉफी|coffee)\s+पीते हैं",
    r"चलो\s+मथुरा",
    r"चलो\s*(?:फिर\s*)?(?:कल\s*)?movie देखने चलते हैं",
    r"चलो\s*(?:फिर\s*)?(?:मैं|हम)\s+ढूंढता",
    r"चलो\s*(?:फिर\s*)?(?:मैं|हम)\s+कुछ",
    r"चलो\s*(?:यार,\s*)?(?:समय बर्बाद ना करें|थोड़ा और इंतजार कर)",
    r"चलो\s+कुछ करना पड़ेगा",
    r"चलो\s+मिलते हैं",
    r"चलो\s+गे",
    r"चलो\s+कोई गेम",
    r"चलो\s+.*(?:खेलते हैं|देखते हैं|सोचते हैं|करते हैं|करें|चलें|जाते हैं|मिलते हैं|पीते हैं|खाते हैं)",
    r"(?:कॉफी|coffee)\s+पीते हैं\s+शाम को",
    r"चलो\s+.*(?:library|शॉप|shop|मथुरा|movie|पिज़्ज़ा)",
    r"चलो\s+भाई,\s*मिलते हैं स्टेशन पर",
    r"चलो\s+फिर\s+कल",
    r"चलो\s+यार,\s*थोड़ा और इंतजार कर",
    r"चलो\s+फिर,\s*bookings करनी हैं",
    r"चलो\s+यार,\s*समय बर्बाद ना करें"
]

WEAK_CUES = [r"चलो", r"\blet'?s\b", r"\bshall we\b", r"आओ"]

NEXT_ACCEPTANCE = [
    r"बिल्कुल", r"हाँ", r"हां", r"मैं भी तैयार",
    r"okay", r"ठीक है", r"मैं excited", r"tickets लेते हैं",
    r"हम दोनों मिलकर करेंगे", r"मैं आ रहा हूँ", r"पक्का",
    r"तैयार हूँ"
]


def classify(row):
    msg = norm(row["message"])
    prev = norm(row["previous_message"])
    nxt = norm(row["next_message"])

    if has(msg, QUESTION_ONLY) and ("?" in msg or "कैसा है" in msg):
        return "Other", 0, "information_seeking_question", 0

    if has(msg, TRANSITIONS):
        return "Conversational Transition", 0, "goodwill_or_transition", 0

    prev_proposal = has(prev, PROPOSALS + [
        r"कॉफी पीते हैं", r"चलो", r"चलते हैं", r"देखते हैं और कुछ"
    ])

    if prev_proposal and has(msg, ACCEPTANCE):
        return "Acceptance", 0, "acceptance_in_context", 0

    if has(msg, COMMITMENTS) and not has(msg, [r"चलो\s*(?:यार,\s*)?(?:मैं|हम)\s+"]):
        return "Commitment", 0, "first_person_commitment", 0

    if has(msg, PROPOSALS):
        return "Proposal", 1, "explicit_action_or_invitation", 0

    if has(msg, WEAK_CUES) and has(nxt, NEXT_ACCEPTANCE) and not has(
        msg, [r"best of luck", r"कैसा है", r"बाद में बात करते हैं"]
    ):
        return "Proposal", 1, "weak_invitation_supported_by_next_message", 0

    if has(msg, WEAK_CUES):
        return "Other", 0, "weak_cue_without_clear_action", 1

    return "Other", 0, "no_proposal_function_detected", 0


def main():
    print("=" * 70)
    print("V5.5.2 PILOT - INDEPENDENT RUNNER")
    print("=" * 70)

    for p in [VALIDATION_PATH, V54_PATH, V551_PATH]:
        if not p.exists():
            raise FileNotFoundError(f"Required input file missing: {p}")

    print("\n[1/5] Loading validation examples...")
    val = pd.read_csv(VALIDATION_PATH, encoding="utf-8-sig")
    print(f"Validation examples: {len(val)}")

    print("\n[2/5] Recovering V5.3 baseline from V5.5.1...")
    baseline = pd.read_csv(
        V551_PATH,
        encoding="utf-8-sig",
        usecols=["validation_id", "proposal_indicator_v5_3"]
    )
    if baseline["validation_id"].duplicated().any():
        raise ValueError("V5.5.1 contains duplicate validation_id values.")

    val = val.drop(columns=["proposal_indicator_v5_3"], errors="ignore")
    val = val.merge(
        baseline,
        on="validation_id",
        how="left",
        validate="one_to_one"
    )
    val["proposal_indicator_v5_3"] = pd.to_numeric(
        val["proposal_indicator_v5_3"], errors="coerce"
    )
    if val["proposal_indicator_v5_3"].isna().any():
        raise ValueError("Could not recover all V5.3 baseline predictions.")
    print("V5.3 baseline recovered for all validation examples.")

    print("\n[3/5] Loading V5.4 context and matching...")
    v54 = pd.read_csv(V54_PATH, encoding="utf-8-sig")
    keys = ["conversation_id", "message_position"]
    context_cols = keys + [
        "speaker", "message", "previous_message", "next_message"
    ]
    missing = [c for c in context_cols if c not in v54.columns]
    if missing:
        raise ValueError(f"Missing columns in V5.4: {missing}")
    if v54.duplicated(keys).any():
        raise ValueError("Duplicate conversation/message-position keys in V5.4.")

    # Use only context columns; validation keeps its original message/speaker.
    context = v54[context_cols].rename(columns={
        "speaker": "speaker_v54",
        "message": "message_v54",
        "previous_message": "previous_message_v54",
        "next_message": "next_message_v54"
    })

    merged = val.merge(
        context,
        on=keys,
        how="left",
        validate="one_to_one"
    )

    if "speaker" not in merged.columns or "message" not in merged.columns:
        raise ValueError("Validation file must contain speaker and message columns.")

    speaker_ok = (
        merged["speaker"].fillna("").astype(str)
        == merged["speaker_v54"].fillna("").astype(str)
    )
    message_ok = (
        merged["message"].fillna("").astype(str)
        == merged["message_v54"].fillna("").astype(str)
    )
    matched = (
        merged["message_v54"].notna()
        & speaker_ok
        & message_ok
    )
    print(f"Successfully matched: {int(matched.sum())}")
    if not matched.all():
        raise ValueError(
            f"Only {int(matched.sum())}/{len(merged)} examples matched consistently."
        )

    merged["previous_message"] = merged["previous_message_v54"]
    merged["next_message"] = merged["next_message_v54"]

    print("\n[4/5] Applying V5.5.2 classification...")
    result = merged.apply(classify, axis=1, result_type="expand")
    result.columns = [
        "proposal_function_v5_5_2",
        "proposal_indicator_v5_5_2",
        "proposal_decision_reason_v5_5_2",
        "proposal_ambiguous_v5_5_2"
    ]
    merged = pd.concat([merged, result], axis=1)

    merged["proposal_prediction_changed"] = (
        merged["proposal_indicator_v5_3"]
        != merged["proposal_indicator_v5_5_2"]
    )

    print("\n[5/5] Saving pilot results...")
    merged.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    function_counts = merged["proposal_function_v5_5_2"].value_counts().to_dict()
    binary_counts = merged["proposal_indicator_v5_5_2"].value_counts().sort_index().to_dict()

    report = {
        "version": "V5.5.2",
        "pilot_examples": int(len(merged)),
        "matched_examples": int(matched.sum()),
        "function_distribution": {str(k): int(v) for k, v in function_counts.items()},
        "binary_distribution": {str(k): int(v) for k, v in binary_counts.items()},
        "changed_predictions_vs_v5_3": int(merged["proposal_prediction_changed"].sum()),
        "ambiguous_examples": int(merged["proposal_ambiguous_v5_5_2"].sum()),
        "note": "Experimental rule-based pilot; predictions are not human-validated."
    }
    OUTPUT_JSON.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("V5.5.2 PILOT COMPLETED")
    print("=" * 70)
    print("\nFUNCTION DISTRIBUTION:")
    print(merged["proposal_function_v5_5_2"].value_counts().to_string())
    print("\nBINARY PROPOSAL DISTRIBUTION:")
    print(merged["proposal_indicator_v5_5_2"].value_counts().sort_index().to_string())
    print(f"\nCHANGED PREDICTIONS VS V5.3: {int(merged['proposal_prediction_changed'].sum())}")
    print(f"AMBIGUOUS EXAMPLES: {int(merged['proposal_ambiguous_v5_5_2'].sum())}")
    print("\nOUTPUT FILES:")
    print(OUTPUT_CSV)
    print(OUTPUT_JSON)
    print("\nNOTE: Pilot predictions are not human-validated.")
    print("V5.3 and V5.4 source files were not modified.")


if __name__ == "__main__":
    main()
