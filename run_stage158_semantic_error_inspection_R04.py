#!/usr/bin/env python3
"""
Stage158 — Semantic Error Inspection and Boundary Analysis
Joins Stage157 OOF predictions to the canonical Stage89 300-record reference file.
No model training, relabelling, or source-file modification is performed.
"""
from pathlib import Path
import argparse
import hashlib
import json
import pandas as pd

EXPECTED_STAGE89_SHA256 = "893404d3a27e4174b80efa138e7cf8d6de6e22b8dd18fa0012686dcc28b0ddd5"
LABELS = ["Proposal", "Acceptance", "Commitment", "Conversational Transition", "Other"]
CONDITIONS = [
    "A_TARGET_ONLY",
    "B_PREVIOUS_PLUS_TARGET",
    "C_TARGET_PLUS_NEXT",
    "D_PREVIOUS_TARGET_NEXT",
]
REQUIRED_SOURCE = [
    "item_id", "conversation_id", "target_message_position", "target_speaker",
    "previous_context", "target_message", "next_context", "function_label"
]
REQUIRED_PREDICTIONS = [
    "item_id", "conversation_id", "function_label", "fold",
    *[c + "_prediction" for c in CONDITIONS],
    *[c + "_correct" for c in CONDITIONS],
]

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser(description="Stage158 semantic error inspection")
    parser.add_argument("--stage157-dir", default="stage157_error_analysis_R04",
                        help="Stage157 R04 output directory")
    parser.add_argument("--stage89-file",
                        default=str(Path("Dialogue_Summarization") / "analysis" /
                                     "stage89_controlled_integration" /
                                     "stage89_review_master_300_AI_ASSISTED_NOT_HUMAN_GOLD.csv"),
                        help="Canonical Stage89 reference CSV")
    parser.add_argument("--output-dir", default="stage158_semantic_error_inspection_R04",
                        help="New output directory; must not already exist")
    args = parser.parse_args()

    stage157_dir = Path(args.stage157_dir)
    source_path = Path(args.stage89_file)
    out = Path(args.output_dir)

    if not stage157_dir.exists():
        raise FileNotFoundError(f"Stage157 directory not found: {stage157_dir.resolve()}")
    if not source_path.exists():
        raise FileNotFoundError(
            f"Stage89 source file not found: {source_path.resolve()}\n"
            "Pass its exact location with --stage89-file."
        )
    if out.exists():
        raise FileExistsError(f"Output directory already exists; refusing to overwrite: {out.resolve()}")
    out.mkdir(parents=True)

    actual_hash = sha256(source_path)
    if actual_hash.lower() != EXPECTED_STAGE89_SHA256:
        raise ValueError(
            "Stage89 SHA-256 does not match the recorded canonical file.\n"
            f"Expected: {EXPECTED_STAGE89_SHA256}\nActual:   {actual_hash}\n"
            "Do not proceed with a different or modified source file without verifying provenance."
        )

    source = pd.read_csv(source_path, dtype={"item_id": str, "conversation_id": str})
    pred_path = stage157_dir / "stage157_aligned_item_predictions.csv"
    if not pred_path.exists():
        raise FileNotFoundError(f"Stage157 aligned predictions missing: {pred_path.resolve()}")
    pred = pd.read_csv(pred_path, dtype={"item_id": str, "conversation_id": str})

    missing_source = sorted(set(REQUIRED_SOURCE) - set(source.columns))
    missing_pred = sorted(set(REQUIRED_PREDICTIONS) - set(pred.columns))
    if missing_source:
        raise ValueError(f"Stage89 source missing required columns: {missing_source}")
    if missing_pred:
        raise ValueError(f"Stage157 aligned predictions missing columns: {missing_pred}")

    if len(source) != 300 or source["item_id"].nunique() != 300:
        raise ValueError("Stage89 source must contain exactly 300 unique item IDs.")
    if len(pred) != 300 or pred["item_id"].nunique() != 300:
        raise ValueError("Stage157 aligned predictions must contain exactly 300 unique item IDs.")
    if source["item_id"].duplicated().any() or pred["item_id"].duplicated().any():
        raise ValueError("Duplicate item IDs detected.")
    if set(source["function_label"]) - set(LABELS):
        raise ValueError("Unexpected Stage89 reference label.")
    if set(pred["function_label"]) - set(LABELS):
        raise ValueError("Unexpected Stage157 reference label.")

    pred_for_join = pred.rename(columns={
        "conversation_id": "conversation_id_stage157",
        "function_label": "function_label_stage157"
    })
    merged = source.merge(
        pred_for_join,
        on="item_id", how="outer", validate="one_to_one", indicator=True
    )
    if not (merged["_merge"] == "both").all():
        counts = merged["_merge"].value_counts().to_dict()
        raise ValueError(f"Stage89/Stage157 item_id join is not complete: {counts}")
    merged = merged.drop(columns=["_merge"])

    if not merged["conversation_id"].equals(merged["conversation_id_stage157"]):
        raise ValueError("conversation_id mismatch after item_id join.")
    if not merged["function_label"].equals(merged["function_label_stage157"]):
        raise ValueError("Reference-label mismatch between Stage89 and Stage157.")

    merged = merged.rename(columns={"function_label": "reference_label"})
    merged = merged.drop(columns=["conversation_id_stage157", "function_label_stage157"])

    # Recreate derived correctness/error indicators after the verified join.
    correct_cols = [c + "_correct" for c in CONDITIONS]
    missing_correct = [c for c in correct_cols if c not in merged.columns]
    if missing_correct:
        raise ValueError(f"Missing correctness columns after join: {missing_correct}")
    merged["error_in_any_condition"] = ~merged[correct_cols].astype(bool).all(axis=1)
    merged["number_of_conditions_wrong"] = (~merged[correct_cols].astype(bool)).sum(axis=1)
    merged["target_only_wrong"] = ~merged["A_TARGET_ONLY_correct"].astype(bool)
    merged["full_context_wrong"] = ~merged["D_PREVIOUS_TARGET_NEXT_correct"].astype(bool)

    # Main semantic review sheet: each affected item appears exactly once.
    review = merged.loc[merged["error_in_any_condition"]].copy()
    review["manual_review_status"] = "pending"
    review["reviewer_decision"] = ""
    review["confirmed_function_label"] = ""
    review["primary_error_cause"] = ""
    review["secondary_error_cause"] = ""
    review["boundary_rule_implicated"] = ""
    review["does_context_change_interpretation"] = ""
    review["review_notes"] = ""

    # Suggested cause codes are prompts for human coding, not assigned labels.
    cause_guide = pd.DataFrame([
        ["LEXICAL_OVERLAP", "Words/phrases associated with another class may dominate."],
        ["SPEECH_ACT_AMBIGUITY", "Communicative intent is genuinely ambiguous."],
        ["PROPOSAL_VS_ACCEPTANCE", "Endorsement of an existing proposal vs new actionable suggestion."],
        ["PROPOSAL_VS_COMMITMENT", "Suggestion to others vs speaker's own intention/promise."],
        ["COMMITMENT_VS_OTHER", "Personal intention/willingness vs generic reaction/opinion."],
        ["TRANSITION_VS_OTHER", "Closing/postponing/redirecting vs ordinary acknowledgement or reaction."],
        ["CONTEXT_DEPENDENT", "Adjacent messages materially change the interpretation."],
        ["CONTEXT_NOISE", "Adjacent text distracts from the target message's speech act."],
        ["MIXED_OR_MULTIPLE_ACTS", "Message contains more than one plausible communicative function."],
        ["REFERENCE_LABEL_UNCLEAR", "Existing provisional reference label appears underspecified."],
        ["INSUFFICIENT_INFORMATION", "Available target and adjacent context do not support a confident decision."],
        ["OTHER", "Cause not captured by the above options."]
    ], columns=["cause_code", "guidance"])
    cause_guide.to_csv(out / "stage158_human_coding_guide.csv", index=False)

    # Long-form error rows, one row for each wrong condition.
    long_rows = []
    for _, row in merged.iterrows():
        for condition in CONDITIONS:
            if not bool(row[condition + "_correct"]):
                long_rows.append({
                    "item_id": row["item_id"],
                    "conversation_id": row["conversation_id"],
                    "fold": row["fold"],
                    "condition": condition,
                    "reference_label": row["reference_label"],
                    "predicted_label": row[condition + "_prediction"],
                    "previous_context": row["previous_context"],
                    "target_message": row["target_message"],
                    "next_context": row["next_context"],
                    "manual_review_status": "pending",
                    "reviewer_decision": "",
                    "primary_error_cause": "",
                    "review_notes": "",
                })
    long_errors = pd.DataFrame(long_rows)

    # Correct-vs-wrong disagreement matrix for each context condition vs target-only.
    disagreement = []
    for condition in CONDITIONS[1:]:
        for _, row in merged.iterrows():
            a = bool(row["A_TARGET_ONLY_correct"])
            b = bool(row[condition + "_correct"])
            if a != b:
                disagreement.append({
                    "comparison": f"{condition} vs A_TARGET_ONLY",
                    "item_id": row["item_id"],
                    "conversation_id": row["conversation_id"],
                    "reference_label": row["reference_label"],
                    "target_only_prediction": row["A_TARGET_ONLY_prediction"],
                    "context_prediction": row[condition + "_prediction"],
                    "change": "FIXED_BY_CONTEXT" if b else "BROKEN_BY_CONTEXT",
                    "previous_context": row["previous_context"],
                    "target_message": row["target_message"],
                    "next_context": row["next_context"],
                    "manual_review_status": "pending",
                    "review_notes": "",
                })
    disagreement_df = pd.DataFrame(disagreement)

    # Summary counts by true class and error condition.
    class_rows = []
    for label in LABELS:
        subset = merged[merged["reference_label"] == label]
        r = {"reference_label": label, "support": len(subset)}
        for condition in CONDITIONS:
            r[condition + "_errors"] = int((~subset[condition + "_correct"]).sum())
        r["errors_in_any_condition"] = int(subset["error_in_any_condition"].sum())
        class_rows.append(r)
    pd.DataFrame(class_rows).to_csv(out / "stage158_error_counts_by_reference_class.csv", index=False)

    review.to_csv(out / "stage158_unique_items_for_semantic_review.csv", index=False)
    long_errors.to_csv(out / "stage158_error_rows_by_condition.csv", index=False)
    disagreement_df.to_csv(out / "stage158_context_fixed_vs_broken_items.csv", index=False)
    merged.to_csv(out / "stage158_all_300_joined_records.csv", index=False)

    # Ensure exports contain no missing source text due to failed join.
    text_missing = {
        col: int(merged[col].isna().sum())
        for col in ["previous_context", "target_message", "next_context"]
    }
    report = [
        "# Stage158 — Semantic Error Inspection: Prepared Review Set",
        "",
        "## Join and provenance checks",
        f"- Stage89 source: `{source_path}`",
        f"- Stage89 SHA-256: `{actual_hash}` (matches recorded canonical hash)",
        f"- Stage89 rows / unique item IDs: {len(source)} / {source['item_id'].nunique()}",
        f"- Stage157 rows / unique item IDs: {len(pred)} / {pred['item_id'].nunique()}",
        "- Join: one-to-one, complete, no unmatched item IDs.",
        "- Conversation IDs and provisional reference labels match across sources.",
        f"- Missing previous/target/next text values after join: `{json.dumps(text_missing)}`",
        "",
        "## Review-set size",
        f"- Unique records misclassified in at least one condition: {len(review)}",
        f"- Error rows across all four conditions: {len(long_errors)}",
        f"- Context disagreement rows vs target-only: {len(disagreement_df)}",
        "",
        "## How to use the review sheets",
        "1. Open `stage158_unique_items_for_semantic_review.csv`.",
        "2. Review the target message first, then use previous/next context only where needed.",
        "3. Fill `reviewer_decision`, `confirmed_function_label`, `primary_error_cause`, `secondary_error_cause`, `boundary_rule_implicated` and `review_notes` based on your own judgement.",
        "4. Use `stage158_context_fixed_vs_broken_items.csv` to compare the same item when context changes the model outcome.",
        "5. Do not treat the model prediction as the correct answer. The existing reference labels are provisional and can themselves be wrong.",
        "",
        "## Suggested review discipline",
        "- Review without changing the classifier or the original Stage89 labels.",
        "- Distinguish a model error from a possible reference-label error.",
        "- Preserve ambiguity instead of forcing a confident label.",
        "- The coding guide contains candidate error-cause codes, not pre-assigned causes.",
        "- Do not describe this review as independent validation unless a separate annotator performs it independently.",
        "",
        "## Research-integrity limitation",
        "Stage89 labels are AI-assisted provisional reference labels, not independent human gold. This script prepares source text and model disagreements for human inspection; it does not adjudicate labels or establish human-gold performance.",
    ]
    (out / "STAGE158_REVIEW_INSTRUCTIONS_AND_PROVENANCE.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    manifest = {
        "stage": "Stage158",
        "purpose": "Prepare joined text and OOF disagreements for semantic human review",
        "stage89_source": str(source_path),
        "stage89_sha256": actual_hash,
        "stage157_prediction_file": str(pred_path),
        "stage157_prediction_sha256": sha256(pred_path),
        "records_in_stage89": len(source),
        "records_in_stage157": len(pred),
        "unique_records_misclassified_in_any_condition": len(review),
        "error_rows_across_conditions": len(long_errors),
        "context_disagreement_rows": len(disagreement_df),
        "join": "one_to_one_complete",
        "conversation_id_match": True,
        "reference_label_match": True,
        "missing_context_values": text_missing,
        "model_retrained": False,
        "source_files_modified": False,
        "labels_are_human_gold": False,
    }
    (out / "stage158_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("STAGE158 REVIEW SET PREPARED")
    print(f"Output directory: {out.resolve()}")
    print(f"Unique records misclassified in any condition: {len(review)}")
    print(f"Error rows across all conditions: {len(long_errors)}")
    print(f"Context disagreement rows: {len(disagreement_df)}")
    print(f"Missing context values: {text_missing}")
    print("No models retrained; no source files modified.")

if __name__ == "__main__":
    main()
