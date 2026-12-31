import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "Dialogue_Summarization" / "analysis"
V54_PATH = ANALYSIS / "message_information_features_v5_4.csv"
VALIDATION_PATH = ANALYSIS / "v5_3_independent_proposal_reannotation_completed.csv"
OUTPUT_CSV = ANALYSIS / "message_information_features_v5_5_2_pilot.csv"
OUTPUT_JSON = ANALYSIS / "message_information_analysis_v5_5_2_pilot.json"

def norm(value):
    if pd.isna(value):
        return ""
    value = unicodedata.normalize("NFC", str(value)).lower()
    value = re.sub(r"\s+", " ", value).strip()
    return value

def has_any(text, patterns):
    return any(re.search(pattern, text, flags=re.I) for pattern in patterns)

TRANSITION_PATTERNS = [
    r"\bbest of luck\b", r"\bgood luck\b", r"\bbye\b",
    r"बाद में बात करते हैं", r"फिर बात करते हैं",
    r"आराम कर ले", r"आराम करो", r"शुभकामनाएं",
]
QUESTION_ONLY_PATTERNS = [
    r"^क्या हमें\s", r"^चलो यार[, ]+तेरा फोन कैसा है",
]
COMMITMENT_PATTERNS = [
    r"\bमैं\s+(?:कल\s+)?(?:बात|मिल|ढूंढ|देख|कर|पता)\w*",
    r"मैं\s*(?:कल\s*)?(?:उनसे|चाचा जी से).{0,35}(?:बात|मिलकर|पता)",
    r"मैं तुम्हारी राह देख रहा हूँ",
]
ACCEPTANCE_PATTERNS = [
    r"^(?:हाँ|हां|okay|ok|ठीक है|बिल्कुल|whatever)",
    r"तुम कहो तो चलते हैं",
    r"तुम्हारी बात सही है",
    r"मैं भी देखना चाहता हूँ",
    r"चलते हैं तुम्हारे",
    r"चलो वह दूसरी शॉप में",
]
PROPOSAL_PATTERNS = [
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
    r"चलो\s+अब\s+शुरू करें",
    r"चलो\s+कोई और तरीका निकालते हैं",
    r"चलो\s+फिर बाद में बात करते हैं",
    r"चलो\s+मथुरा\?",
    r"चलो\s+यार,\s*समय बर्बाद ना करें",
]
WEAK_CUE = [r"चलो", r"\blet'?s\b", r"\bshall we\b", r"आओ"]

def classify(row):
    msg = norm(row.get("message", ""))
    prev = norm(row.get("previous_message", ""))
    nxt = norm(row.get("next_message", ""))

    # A question seeking information is not a proposal merely because it starts with "chalo".
    if has_any(msg, QUESTION_ONLY_PATTERNS) and ("?" in msg or "कैसा है" in msg):
        return "Other", 0, "information_seeking_question", 0

    # Closing/goodwill functions take precedence over a weak "chalo" cue.
    if has_any(msg, TRANSITION_PATTERNS):
        return "Conversational Transition", 0, "goodwill_or_transition", 0

    # Explicit acceptance of an earlier suggestion.
    prev_has_proposal = has_any(prev, PROPOSAL_PATTERNS + [
        r"कॉफी पीते हैं", r"चलो", r"चलते हैं", r"देखते हैं और कुछ"
    ])
    if prev_has_proposal and has_any(msg, ACCEPTANCE_PATTERNS):
        return "Acceptance", 0, "acceptance_in_context", 0

    # Personal first-person commitment, distinct from an invitation.
    if has_any(msg, COMMITMENT_PATTERNS) and not has_any(msg, [
        r"चलो\s*(?:यार,\s*)?(?:मैं|हम)\s+"
    ]):
        return "Commitment", 0, "first_person_commitment", 0

    # Explicit action suggestions and invitations.
    if has_any(msg, PROPOSAL_PATTERNS):
        return "Proposal", 1, "explicit_action_or_invitation", 0

    # Contextual proposal: a weak invitation followed by a clear acceptance.
    next_accepts = has_any(nxt, [
        r"बिल्कुल", r"हाँ", r"हां", r"मैं भी तैयार", r"okay", r"ठीक है",
        r"मैं excited", r"tickets लेते हैं", r"हम दोनों मिलकर करेंगे",
        r"मैं आ रहा हूँ", r"पक्का", r"तैयार हूँ"
    ])
    if has_any(msg, WEAK_CUE) and next_accepts and not has_any(msg, [
        r"best of luck", r"कैसा है", r"बाद में बात करते हैं"
    ]):
        return "Proposal", 1, "weak_invitation_supported_by_next_message", 0

    # Unspecified action / weak cue remains uncertain rather than being forced positive.
    if has_any(msg, WEAK_CUE) or msg.startswith("चलो"):
        return "Other", 0, "weak_cue_without_clear_action", 1

    return "Other", 0, "no_proposal_function_detected", 0

def main():
    for path in (V54_PATH, VALIDATION_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required input file not found: {path}")

    print("=" * 70)
    print("V5.5.2 CONTEXT-AWARE PROPOSAL DETECTION - PILOT")
    print("=" * 70)
    print("\n[1/5] Loading validation examples...")
    val = pd.read_csv(VALIDATION_PATH, encoding="utf-8-sig")
    print(f"Validation examples: {len(val)}")

    print("\n[2/5] Loading V5.4 context fields...")
    v54 = pd.read_csv(V54_PATH, encoding="utf-8-sig")
    print(f"V5.4 messages loaded: {len(v54)}")

    print("\n[3/5] Matching validation examples...")
    key = ["conversation_id", "message_position"]
    required = key + ["speaker", "message", "previous_message", "next_message"]
    missing = [c for c in required if c not in v54.columns]
    if missing:
        raise ValueError(f"Missing V5.4 columns: {missing}")

    context = v54[required].copy()
    merged = val.merge(context, on=key, how="left", suffixes=("_validation", "_v54"))
    # Prefer exact V5.4 message context, but verify speaker and message against validation.
    if "speaker_validation" in merged.columns:
        bad_speaker = merged["speaker_validation"].fillna("").astype(str) != merged["speaker_v54"].fillna("").astype(str)
    else:
        bad_speaker = pd.Series(False, index=merged.index)
    if "message_validation" in merged.columns:
        bad_message = merged["message_validation"].fillna("").astype(str) != merged["message_v54"].fillna("").astype(str)
    else:
        bad_message = pd.Series(False, index=merged.index)
    matched = merged["message_v54"].notna() & ~bad_speaker & ~bad_message
    print(f"Successfully matched: {int(matched.sum())}")
    if not matched.all():
        raise ValueError(f"Only {int(matched.sum())}/{len(merged)} examples matched consistently.")

    merged["speaker"] = merged["speaker_v54"] if "speaker_v54" in merged.columns else merged["speaker"]
    merged["message"] = merged["message_v54"] if "message_v54" in merged.columns else merged["message"]
    merged["previous_message"] = merged["previous_message_v54"] if "previous_message_v54" in merged.columns else merged["previous_message"]
    merged["next_message"] = merged["next_message_v54"] if "next_message_v54" in merged.columns else merged["next_message"]

    print("\n[4/5] Applying V5.5.2 classification...")
    results = merged.apply(classify, axis=1, result_type="expand")
    results.columns = [
        "proposal_function_v5_5_2",
        "proposal_indicator_v5_5_2",
        "proposal_decision_reason_v5_5_2",
        "proposal_ambiguous_v5_5_2",
    ]
    merged = pd.concat([merged, results], axis=1)
    original_col = "proposal_indicator_v5_3"
    if original_col not in merged.columns:
        raise ValueError(f"Validation file missing expected column: {original_col}")
    merged["proposal_prediction_changed"] = (
        pd.to_numeric(merged[original_col], errors="coerce")
        != merged["proposal_indicator_v5_5_2"]
    )

    print("\n[5/5] Generating pilot report...")
    merged.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    distribution = merged["proposal_function_v5_5_2"].value_counts().to_dict()
    binary = merged["proposal_indicator_v5_5_2"].value_counts().sort_index().to_dict()
    report = {
        "version": "V5.5.2",
        "pilot_examples": int(len(merged)),
        "matched_examples": int(matched.sum()),
        "function_distribution": {str(k): int(v) for k, v in distribution.items()},
        "binary_distribution": {str(k): int(v) for k, v in binary.items()},
        "changed_predictions_vs_v5_3": int(merged["proposal_prediction_changed"].sum()),
        "ambiguous_examples": int(merged["proposal_ambiguous_v5_5_2"].sum()),
        "note": "Experimental rule-based pilot; predictions are not human-validated."
    }
    OUTPUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 70)
    print("V5.5.2 PILOT COMPLETED")
    print("=" * 70)
    print("\nFUNCTION DISTRIBUTION:")
    print(merged["proposal_function_v5_5_2"].value_counts().to_string())
    print("\nBINARY PROPOSAL DISTRIBUTION:")
    print(merged["proposal_indicator_v5_5_2"].value_counts().sort_index().to_string())
    print(f"\nCHANGED PREDICTIONS VS V5.3: {report['changed_predictions_vs_v5_3']}")
    print(f"AMBIGUOUS EXAMPLES: {report['ambiguous_examples']}")
    print("\nOUTPUT FILES:")
    print(OUTPUT_CSV)
    print(OUTPUT_JSON)
    print("\nIMPORTANT:")
    print("These are pilot predictions, not human-validated results.")
    print("V5.3 and V5.4 source files were not modified.")

if __name__ == "__main__":
    main()
