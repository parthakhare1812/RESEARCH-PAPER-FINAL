#!/usr/bin/env python3
"""
Stage159 — Blinded Human Review of Conversational Transition
Creates a blind review sheet for the 12 Stage158 records provisionally labelled
Conversational Transition. The review sheet excludes provisional labels and
model predictions. A separate key file preserves them for later comparison.
"""
from pathlib import Path
import argparse
import hashlib
import json
import zipfile
import pandas as pd

EXPECTED_TRANSITION_SUPPORT = 12
SOURCE_NAME = "stage158_all_300_joined_records.csv"

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage158-dir", default="stage158_semantic_error_inspection_R04")
    ap.add_argument("--output-dir", default="stage159_transition_blind_review_R01")
    args = ap.parse_args()

    src_dir = Path(args.stage158_dir)
    src = src_dir / SOURCE_NAME
    out = Path(args.output_dir)

    if not src.exists():
        raise FileNotFoundError(
            f"Required Stage158 joined file not found: {src.resolve()}\n"
            "Run from the RP-CODE directory or pass --stage158-dir with the exact folder."
        )
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out.resolve()}")

    df = pd.read_csv(src, dtype={"item_id": str, "conversation_id": str})
    required = [
        "item_id", "conversation_id", "target_message_position", "target_speaker",
        "previous_context", "target_message", "next_context", "reference_label",
        "A_TARGET_ONLY_prediction", "B_PREVIOUS_PLUS_TARGET_prediction",
        "C_TARGET_PLUS_NEXT_prediction", "D_PREVIOUS_TARGET_NEXT_prediction",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Stage158 joined file missing columns: {missing}")
    if len(df) != 300 or df.item_id.nunique() != 300:
        raise ValueError("Expected exactly 300 unique Stage158 records.")

    subset = df[df["reference_label"].eq("Conversational Transition")].copy()
    if len(subset) != EXPECTED_TRANSITION_SUPPORT or subset.item_id.nunique() != EXPECTED_TRANSITION_SUPPORT:
        raise ValueError(
            f"Expected {EXPECTED_TRANSITION_SUPPORT} provisional Transition records; "
            f"found {len(subset)} rows and {subset.item_id.nunique()} unique IDs."
        )
    for col in ["target_message", "previous_context", "next_context"]:
        if subset[col].isna().any():
            raise ValueError(f"Missing text in {col}; refusing to create an incomplete review sheet.")

    out.mkdir(parents=True)

    # Blind review sheet: no provisional label, model predictions, or fold details.
    blind = subset[[
        "item_id", "target_speaker", "previous_context", "target_message", "next_context"
    ]].copy()
    blind.insert(0, "review_order", range(1, len(blind) + 1))
    blind["human_label"] = ""
    blind["decision"] = ""
    blind["confidence_1_to_5"] = ""
    blind["primary_reasoning"] = ""
    blind["boundary_rule_applied"] = ""
    blind["ambiguous_or_insufficient_context"] = ""
    blind["reviewer_notes"] = ""
    blind.to_csv(out / "stage159_BLINDED_transition_review.csv", index=False, encoding="utf-8-sig")

    # Restricted comparison key. Do not consult before completing the blind sheet.
    key_cols = [
        "item_id", "conversation_id", "reference_label",
        "A_TARGET_ONLY_prediction", "B_PREVIOUS_PLUS_TARGET_prediction",
        "C_TARGET_PLUS_NEXT_prediction", "D_PREVIOUS_TARGET_NEXT_prediction",
    ]
    if "fold" in subset.columns:
        key_cols.append("fold")
    key = subset[key_cols].copy()
    key.to_csv(out / "stage159_RESTRICTED_reference_and_prediction_key.csv", index=False)

    taxonomy = pd.DataFrame([
        ["Proposal", "Introduces/recommends/invites/directs an identifiable action, activity, plan or course of action. Actionable advice counts."],
        ["Acceptance", "Endorses an existing proposal without adding a distinct actionable suggestion."],
        ["Commitment", "Speaker's own intention, promise, willingness or responsibility."],
        ["Conversational Transition", "Closes, postpones, abandons or redirects the conversation without proposing a substantive activity."],
        ["Other", "Reaction, opinion, acknowledgement, question, request for suggestions, wish, abstract encouragement, or none of the above."],
    ], columns=["label", "boundary_definition"])
    taxonomy.to_csv(out / "stage159_taxonomy_reference.csv", index=False)

    instructions = """# Stage159 — Blinded Conversational Transition Review

## Objective
Independently inspect the 12 messages that currently carry the provisional reference label
`Conversational Transition`. Decide the communicative function from the message and available
conversation context, without seeing the old reference label or any model predictions.

## Blind-review rule
Complete `stage159_BLINDED_transition_review.csv` first. Do not open
`stage159_RESTRICTED_reference_and_prediction_key.csv` until all 12 decisions are recorded.
The key is provided for later audit, not for guiding the initial judgement.

## Review order
1. Read the target message first.
2. Read previous and next context only to resolve the target's communicative function.
3. Assign exactly one taxonomy label, or use `Ambiguous` if the evidence does not support a confident decision.
4. Choose `Agree`, `Disagree`, or `Ambiguous` in the decision column relative to the current working hypothesis only after the label decision is made. Since the old label is blinded, leave this field blank until the key is unsealed, or use `Not applicable` during blind review.
5. Record confidence from 1 (very low) to 5 (very high).
6. Explain the boundary rule applied. Do not use model predictions as evidence.

## Taxonomy
- Proposal: identifiable action/activity/plan recommended, invited, directed or proposed; actionable advice counts.
- Acceptance: endorsement of an existing proposal without a distinct new actionable suggestion.
- Commitment: speaker's own intention, promise, willingness or responsibility.
- Conversational Transition: closes, postpones, abandons or redirects the conversation without proposing substantive activity.
- Other: reactions, opinions, acknowledgements, questions, requests for suggestions, wishes, abstract encouragement, or messages outside the other classes.

## Important distinctions
- “Let's” alone is not sufficient for Proposal.
- Personal intention is Commitment unless a distinct actionable suggestion is added.
- Acceptance of an existing suggestion is not a new Proposal.
- A closing or postponement can be Transition; a substantive activity recommendation is Proposal.
- Preserve ambiguity when more than one label remains plausible.

## After completion
Save the filled blind CSV. Only then inspect the restricted key and compare your judgements with the provisional labels and model outputs. Keep human judgement, model error and possible reference-label error as separate fields.

## Research integrity
This is one reviewer's blinded inspection. It is not independent multi-annotator validation, adjudication, or inter-annotator agreement. Do not report it as human-gold performance.
"""
    (out / "STAGE159_REVIEW_PROTOCOL.md").write_text(instructions, encoding="utf-8")

    manifest = {
        "stage": "Stage159",
        "purpose": "Blinded single-reviewer inspection of provisional Conversational Transition examples",
        "input_file": str(src),
        "input_sha256": sha256(src),
        "input_records": len(df),
        "selected_records": len(subset),
        "selected_unique_item_ids": int(subset.item_id.nunique()),
        "blind_sheet_excludes_reference_label": "reference_label" not in blind.columns,
        "blind_sheet_excludes_model_predictions": not any(c.endswith("_prediction") for c in blind.columns),
        "restricted_key_contains_reference_and_predictions": True,
        "models_retrained": False,
        "source_files_modified": False,
        "review_status": "prepared_not_yet_completed",
        "human_gold_established": False,
    }
    (out / "stage159_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    zip_path = out.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob("*")):
            if f.is_file():
                z.write(f, arcname=Path(out.name) / f.relative_to(out))
    with zipfile.ZipFile(zip_path) as z:
        bad = z.testzip()
    print("STAGE159 BLINDED REVIEW PACKAGE PREPARED")
    print(f"Output directory: {out.resolve()}")
    print(f"ZIP package: {zip_path.resolve()}")
    print(f"Selected records: {len(subset)}")
    print(f"Missing text values: {int(subset[['previous_context','target_message','next_context']].isna().sum().sum())}")
    print(f"ZIP integrity: {'PASS' if bad is None else 'FAIL'}")
    print("Complete the blind CSV before opening the restricted key.")

if __name__ == "__main__":
    main()
