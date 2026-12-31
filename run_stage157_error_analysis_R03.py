#!/usr/bin/env python3
"""
Stage157 — OOF Error Profile and Context-Condition Disagreement Analysis
Reads the four Stage156 OOF prediction CSVs. Does not retrain models or alter Stage156.
"""
from pathlib import Path
import json
import hashlib
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

BASE = Path("stage156_context_ablation_E2_fixed_R02")
OUT = Path("stage157_error_analysis_R03")
LABELS = ["Proposal", "Acceptance", "Commitment", "Conversational Transition", "Other"]
CONDITIONS = [
    "A_TARGET_ONLY",
    "B_PREVIOUS_PLUS_TARGET",
    "C_TARGET_PLUS_NEXT",
    "D_PREVIOUS_TARGET_NEXT",
]
ID_COL = "item_id"

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def main():
    if not BASE.exists():
        raise FileNotFoundError(
            f"Cannot find {BASE.resolve()}. Run this script from the RP-CODE folder "
            "containing stage156_context_ablation_E2_fixed_R02."
        )
    OUT.mkdir(parents=True, exist_ok=False)
    frames = {}
    for condition in CONDITIONS:
        p = BASE / f"{condition}_oof_predictions.csv"
        if not p.exists():
            raise FileNotFoundError(f"Required prediction file missing: {p}")
        df = pd.read_csv(p)
        required = {ID_COL, "conversation_id", "function_label", "predicted_label", "fold"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{p.name} missing columns: {sorted(missing)}")
        if df[ID_COL].duplicated().any():
            raise ValueError(f"Duplicate item_id in {p.name}")
        if len(df) != 300:
            raise ValueError(f"Expected 300 rows in {p.name}; found {len(df)}")
        if set(df["function_label"]) - set(LABELS):
            raise ValueError(f"Unexpected reference labels in {p.name}")
        if set(df["predicted_label"]) - set(LABELS):
            raise ValueError(f"Unexpected predicted labels in {p.name}")
        frames[condition] = df

    # Verify identical sample, labels, groups and folds across conditions.
    ref = frames[CONDITIONS[0]].set_index(ID_COL).sort_index()
    for condition, df in frames.items():
        cur = df.set_index(ID_COL).sort_index()
        for col in ["function_label", "conversation_id", "fold"]:
            if not cur[col].equals(ref[col]):
                raise ValueError(f"{condition}: {col} differs from target-only condition.")
    # One row per item, with aligned outputs.
    wide = ref[["conversation_id", "function_label", "fold"]].copy()
    wide[ID_COL] = wide.index
    wide.index = range(len(wide))
    for condition, df in frames.items():
        cur = df.set_index(ID_COL).sort_index()
        wide[condition + "_prediction"] = cur["predicted_label"]
        wide[condition + "_correct"] = cur["predicted_label"].eq(cur["function_label"])
    wide.reset_index(drop=True).to_csv(OUT / "stage157_aligned_item_predictions.csv", index=False)

    # Aggregate and per-class metrics.
    aggregate = []
    per_class = []
    for condition, df in frames.items():
        y, pred = df["function_label"], df["predicted_label"]
        aggregate.append({
            "condition": condition,
            "accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, labels=LABELS, average="macro", zero_division=0),
            "weighted_f1": f1_score(y, pred, labels=LABELS, average="weighted", zero_division=0),
            "errors": int((y != pred).sum()),
            "correct": int((y == pred).sum()),
        })
        rep = classification_report(y, pred, labels=LABELS, output_dict=True, zero_division=0)
        for label in LABELS:
            per_class.append({
                "condition": condition, "class": label,
                "support": int(rep[label]["support"]),
                "precision": rep[label]["precision"],
                "recall": rep[label]["recall"],
                "f1": rep[label]["f1-score"],
            })
        cm = pd.DataFrame(confusion_matrix(y, pred, labels=LABELS), index=LABELS, columns=LABELS)
        cm.to_csv(OUT / f"{condition}_confusion_matrix_recomputed.csv")
        (OUT / f"{condition}_classification_report_recomputed.txt").write_text(
            classification_report(y, pred, labels=LABELS, zero_division=0),
            encoding="utf-8"
        )
    pd.DataFrame(aggregate).to_csv(OUT / "stage157_aggregate_metrics.csv", index=False)
    pd.DataFrame(per_class).to_csv(OUT / "stage157_per_class_metrics.csv", index=False)

    # Pairwise per-item changes versus target-only.
    baseline = wide["A_TARGET_ONLY_correct"]
    transitions = []
    pairwise = []
    for condition in CONDITIONS[1:]:
        now = wide[condition + "_correct"]
        improved = (~baseline) & now
        worsened = baseline & (~now)
        unchanged_correct = baseline & now
        unchanged_wrong = (~baseline) & (~now)
        pairwise.append({
            "comparison": f"{condition} vs A_TARGET_ONLY",
            "context_condition_correct": int(now.sum()),
            "improved_items": int(improved.sum()),
            "worsened_items": int(worsened.sum()),
            "unchanged_correct": int(unchanged_correct.sum()),
            "unchanged_wrong": int(unchanged_wrong.sum()),
            "net_correct_change": int(now.sum() - baseline.sum()),
        })
        for idx in wide.index[improved]:
            transitions.append({"comparison": f"{condition} vs A_TARGET_ONLY",
                                "item_id": wide.loc[idx, ID_COL],
                                "conversation_id": wide.loc[idx, "conversation_id"],
                                "reference_label": wide.loc[idx, "function_label"],
                                "target_only_prediction": wide.loc[idx, "A_TARGET_ONLY_prediction"],
                                "context_prediction": wide.loc[idx, condition + "_prediction"],
                                "change": "FIXED"})
        for idx in wide.index[worsened]:
            transitions.append({"comparison": f"{condition} vs A_TARGET_ONLY",
                                "item_id": wide.loc[idx, ID_COL],
                                "conversation_id": wide.loc[idx, "conversation_id"],
                                "reference_label": wide.loc[idx, "function_label"],
                                "target_only_prediction": wide.loc[idx, "A_TARGET_ONLY_prediction"],
                                "context_prediction": wide.loc[idx, condition + "_prediction"],
                                "change": "BROKE"})
    pd.DataFrame(pairwise).to_csv(OUT / "stage157_context_vs_target_only_counts.csv", index=False)
    pd.DataFrame(transitions).to_csv(OUT / "stage157_changed_item_ids.csv", index=False)

    # Confusion-pair counts and item IDs, by condition.
    confusion_rows = []
    for condition, df in frames.items():
        errors = df[df["function_label"] != df["predicted_label"]]
        grouped = errors.groupby(["function_label", "predicted_label"], dropna=False)
        for (actual, predicted), group in grouped:
            confusion_rows.append({
                "condition": condition,
                "reference_class": actual,
                "predicted_class": predicted,
                "error_count": len(group),
                "item_ids": ";".join(group[ID_COL].astype(str)),
            })
    pd.DataFrame(confusion_rows).to_csv(OUT / "stage157_confusion_error_pairs.csv", index=False)

    # Export all error IDs by condition and reference class for subsequent text review.
    review_rows = []
    for condition, df in frames.items():
        for _, row in df[df["function_label"] != df["predicted_label"]].iterrows():
            review_rows.append({
                "condition": condition,
                "item_id": row[ID_COL],
                "conversation_id": row["conversation_id"],
                "fold": row["fold"],
                "reference_label": row["function_label"],
                "predicted_label": row["predicted_label"],
                "review_status": "pending_text_review",
                "review_notes": "",
            })
    pd.DataFrame(review_rows).to_csv(OUT / "stage157_error_review_queue.csv", index=False)

    # Reproducibility manifest.
    manifest = {
        "stage": "Stage157",
        "purpose": "Post-hoc analysis of Stage156 OOF errors; no model retraining",
        "input_directory": str(BASE),
        "conditions": CONDITIONS,
        "labels": LABELS,
        "input_sha256": {
            f"{c}_oof_predictions.csv": sha256(BASE / f"{c}_oof_predictions.csv")
            for c in CONDITIONS
        },
        "checks": {
            "rows_per_condition": 300,
            "unique_item_ids_per_condition": 300,
            "same_item_ids_reference_labels_conversation_ids_and_folds": True,
            "model_retrained": False,
            "stage156_files_modified": False,
        },
        "note": "Error categories are label-confusion patterns only. Linguistic/semantic diagnosis requires inspecting source messages."
    }
    (OUT / "stage157_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Compact report.
    agg = pd.DataFrame(aggregate)
    pc = pd.DataFrame(per_class)
    pw = pd.DataFrame(pairwise)
    lines = [
        "# Stage157 — OOF Error Profile and Context Disagreement",
        "",
        "## Scope",
        "This phase analyses saved Stage156 out-of-fold predictions. It does not retrain models, alter Stage156 outputs, or claim human-gold validation.",
        "",
        "## Aggregate metrics",
        "| Condition | Accuracy | Macro-F1 | Weighted-F1 | Errors |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in aggregate:
        lines.append(f"| {r['condition']} | {r['accuracy']:.2%} | {r['macro_f1']:.2%} | {r['weighted_f1']:.2%} | {r['errors']} |")
    lines += ["", "## Per-class F1", "| Condition | Class | Support | Precision | Recall | F1 |", "|---|---|---:|---:|---:|---:|"]
    for r in per_class:
        lines.append(f"| {r['condition']} | {r['class']} | {r['support']} | {r['precision']:.2%} | {r['recall']:.2%} | {r['f1']:.2%} |")
    lines += ["", "## Context changes relative to target-only", "| Comparison | Fixed | Broke | Unchanged correct | Unchanged wrong | Net correct change |", "|---|---:|---:|---:|---:|---:|"]
    for r in pairwise:
        lines.append(f"| {r['comparison']} | {r['improved_items']} | {r['worsened_items']} | {r['unchanged_correct']} | {r['unchanged_wrong']} | {r['net_correct_change']} |")
    lines += [
        "",
        "## Interpretation boundary",
        "These outputs identify which reference/predicted class pairs account for errors and which item IDs change when context is added. They do not reveal the linguistic cause because Stage156 prediction files contain IDs and labels, not message text.",
        "",
        "All labels remain AI-assisted provisional reference labels. Semantic error adjudication and any claims about true model generalisation require independent human annotations and a suitably independent evaluation sample.",
        "",
        "## Files",
        "- `stage157_aggregate_metrics.csv`",
        "- `stage157_per_class_metrics.csv`",
        "- `stage157_confusion_error_pairs.csv`",
        "- `stage157_context_vs_target_only_counts.csv`",
        "- `stage157_changed_item_ids.csv`",
        "- `stage157_error_review_queue.csv`",
        "- `stage157_aligned_item_predictions.csv`",
        "- Recomputed confusion matrices and classification reports",
        "- `stage157_manifest.json`",
    ]
    (OUT / "STAGE157_ERROR_ANALYSIS_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("STAGE157 ANALYSIS COMPLETED")
    print(f"Output directory: {OUT.resolve()}")
    print(pd.DataFrame(aggregate).to_string(index=False))
    print("\nContext changes vs target-only:")
    print(pd.DataFrame(pairwise).to_string(index=False))

if __name__ == "__main__":
    main()
