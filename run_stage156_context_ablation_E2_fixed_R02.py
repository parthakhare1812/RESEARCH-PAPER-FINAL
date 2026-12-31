#!/usr/bin/env python
"""
Stage156 — Controlled Context Ablation Study
Fixed classifier: word + character TF-IDF + class-balanced Logistic Regression.

Conditions:
A. TARGET_ONLY
B. PREVIOUS_PLUS_TARGET
C. TARGET_PLUS_NEXT
D. PREVIOUS_TARGET_NEXT (full-context E2 reproduction)

All conditions use the same five StratifiedGroupKFold splits, the same labels,
the same vectorizer settings, and the same Logistic Regression settings.
Vectorizers and classifiers are fitted independently inside each training fold.

Reference labels are AI-assisted provisional labels, NOT human gold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

LABELS = [
    "Proposal",
    "Acceptance",
    "Commitment",
    "Conversational Transition",
    "Other",
]
SEED = 20261228
N_SPLITS = 5
EXPECTED_DATA_SHA256 = (
    "893404d3a27e4174b80efa138e7cf8d6"
    "de6e22b8dd18fa0012686dcc28b0ddd5"
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = (
    PROJECT_ROOT
    / "Dialogue_Summarization"
    / "analysis"
    / "stage89_controlled_integration"
    / "stage89_review_master_300_AI_ASSISTED_NOT_HUMAN_GOLD.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "stage156_context_ablation_E2_fixed_R02"

REQUIRED_COLUMNS = [
    "item_id",
    "conversation_id",
    "previous_context",
    "target_message",
    "next_context",
    "function_label",
]

CONDITIONS = {
    "A_TARGET_ONLY": ("target",),
    "B_PREVIOUS_PLUS_TARGET": ("previous", "target"),
    "C_TARGET_PLUS_NEXT": ("target", "next"),
    "D_PREVIOUS_TARGET_NEXT": ("previous", "target", "next"),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_text(value) -> str:
    return "" if pd.isna(value) else str(value)


def build_text(row, components):
    parts = []
    marker = {
        "previous": "[PREVIOUS]",
        "target": "[TARGET]",
        "next": "[NEXT]",
    }
    value_key = {
        "previous": "previous_context",
        "target": "target_message",
        "next": "next_context",
    }
    for component in components:
        parts.append(marker[component] + " " + safe_text(getattr(row, value_key[component])))
    return " ".join(parts)


def make_model():
    features = FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                min_df=1,
                sublinear_tf=True,
                max_features=50000,
            ),
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(3, 5),
                min_df=1,
                sublinear_tf=True,
                max_features=100000,
            ),
        ),
    ])
    return Pipeline([
        ("features", features),
        (
            "classifier",
            LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=SEED,
                solver="lbfgs",
            ),
        ),
    ])


def metric_block(y_true, y_pred):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=LABELS,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(
            y_true, y_pred, labels=LABELS, average="macro", zero_division=0
        )),
        "weighted_f1": float(f1_score(
            y_true, y_pred, labels=LABELS, average="weighted", zero_division=0
        )),
        "per_class": {
            label: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate(LABELS)
        },
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=LABELS
        ).tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default=str(DATA_PATH),
        help="Stage89 AI-assisted provisional CSV",
    )
    parser.add_argument(
        "--output-dir",
        default=str(OUTPUT_DIR),
        help="New output directory; must not already exist",
    )
    args = parser.parse_args()

    data_path = Path(args.input)
    output_dir = Path(args.output_dir)

    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists; refusing to overwrite: {output_dir}"
        )
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    actual_hash = sha256_file(data_path)
    if actual_hash.lower() != EXPECTED_DATA_SHA256.lower():
        raise ValueError(
            "Dataset SHA-256 mismatch. Stop without running.\n"
            f"Expected: {EXPECTED_DATA_SHA256}\nActual: {actual_hash}"
        )

    source = pd.read_csv(data_path)
    missing = [column for column in REQUIRED_COLUMNS if column not in source.columns]
    if missing:
        raise ValueError(f"Required columns missing: {missing}")
    if len(source) != 300:
        raise ValueError(f"Expected 300 rows; found {len(source)}")
    if source[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Missing values found in required columns.")
    if source["item_id"].duplicated().any():
        raise ValueError("Duplicate item_id values found.")
    if source["conversation_id"].duplicated().any():
        raise ValueError("Duplicate conversation_id values found.")
    if set(source["function_label"].astype(str)) != set(LABELS):
        raise ValueError("Unexpected/missing class labels.")

    output_dir.mkdir(parents=True, exist_ok=False)

    y = source["function_label"].astype(str).to_numpy()
    groups = source["conversation_id"].astype(str).to_numpy()

    # Generate the split list once and reuse it for every ablation condition.
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED,
    )
    splits = list(splitter.split(np.zeros(len(source)), y, groups))

    split_manifest = []
    for fold, (train_idx, validation_idx) in enumerate(splits, start=1):
        overlap = set(groups[train_idx]).intersection(set(groups[validation_idx]))
        if overlap:
            raise RuntimeError(f"Group leakage detected in fold {fold}.")
        if set(y[train_idx]) != set(LABELS):
            raise RuntimeError(f"Training fold {fold} does not contain all five classes.")
        split_manifest.append({
            "fold": fold,
            "train_rows": int(len(train_idx)),
            "validation_rows": int(len(validation_idx)),
            "group_overlap": len(overlap),
            "validation_class_counts": {
                label: int(np.sum(y[validation_idx] == label))
                for label in LABELS
            },
            "validation_item_ids": source.iloc[validation_idx]["item_id"].astype(str).tolist(),
        })

    all_condition_metrics = {}
    summary_rows = []
    fold_rows = []

    print("Stage156 dataset verified:", len(source))
    print("Dataset SHA-256:", actual_hash)
    print("Unique conversations:", source["conversation_id"].nunique())
    print("Using identical fold assignments for all four conditions.")

    total_start = time.time()

    for condition_name, components in CONDITIONS.items():
        print(f"\n=== {condition_name} ===")
        texts = [
            build_text(row, components)
            for row in source.itertuples(index=False)
        ]

        oof_predictions = np.empty(len(source), dtype=object)
        oof_fold = np.full(len(source), -1, dtype=int)
        appearances = np.zeros(len(source), dtype=int)
        per_fold = []

        for fold, (train_idx, validation_idx) in enumerate(splits, start=1):
            model = make_model()
            model.fit(
                [texts[i] for i in train_idx],
                y[train_idx],
            )
            predictions = model.predict(
                [texts[i] for i in validation_idx]
            )

            oof_predictions[validation_idx] = predictions
            oof_fold[validation_idx] = fold
            appearances[validation_idx] += 1

            fold_metrics = metric_block(y[validation_idx], predictions)
            fold_result = {
                "condition": condition_name,
                "fold": fold,
                "train_rows": int(len(train_idx)),
                "validation_rows": int(len(validation_idx)),
                "accuracy": fold_metrics["accuracy"],
                "macro_f1": fold_metrics["macro_f1"],
                "weighted_f1": fold_metrics["weighted_f1"],
            }
            per_fold.append(fold_result)
            fold_rows.append(fold_result)

            print(
                f"Fold {fold}/{N_SPLITS} | "
                f"Accuracy {fold_metrics['accuracy']:.4f} | "
                f"Macro-F1 {fold_metrics['macro_f1']:.4f}",
                flush=True,
            )

        if not np.all(appearances == 1):
            raise RuntimeError(
                f"{condition_name}: each record must be validated exactly once."
            )
        if np.any(oof_fold < 1):
            raise RuntimeError(f"{condition_name}: missing fold assignments.")

        overall = metric_block(y, oof_predictions)
        all_condition_metrics[condition_name] = {
            "components": list(components),
            "metrics": overall,
            "fold_results": per_fold,
        }

        pred_df = source[
            ["item_id", "conversation_id", "function_label"]
        ].copy()
        pred_df["predicted_label"] = oof_predictions
        pred_df["fold"] = oof_fold
        pred_df["correct"] = (
            pred_df["function_label"] == pred_df["predicted_label"]
        )
        pred_df.to_csv(
            output_dir / f"{condition_name}_oof_predictions.csv",
            index=False,
        )

        pd.DataFrame(
            overall["confusion_matrix"],
            index=LABELS,
            columns=LABELS,
        ).to_csv(output_dir / f"{condition_name}_confusion_matrix.csv")

        report_text = classification_report(
            y,
            oof_predictions,
            labels=LABELS,
            target_names=LABELS,
            zero_division=0,
        )
        (output_dir / f"{condition_name}_classification_report.txt").write_text(
            report_text,
            encoding="utf-8",
        )

        summary_rows.append({
            "condition": condition_name,
            "included_context": " + ".join(components),
            "accuracy": overall["accuracy"],
            "macro_f1": overall["macro_f1"],
            "weighted_f1": overall["weighted_f1"],
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / "stage156_context_ablation_summary.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(
        output_dir / "stage156_fold_level_metrics.csv", index=False
    )

    # The full-context condition is the reproduction check for E2.
    full_metrics = all_condition_metrics["D_PREVIOUS_TARGET_NEXT"]["metrics"]
    expected_e2 = {
        "accuracy": 0.6133333333333333,
        "macro_f1": 0.366966,
        "weighted_f1": 0.592153,
    }
    reproduction_check = {}
    for metric_name, expected_value in expected_e2.items():
        actual_value = full_metrics[metric_name]
        reproduction_check[metric_name] = {
            "expected_reference": expected_value,
            "observed": actual_value,
            "absolute_difference": abs(actual_value - expected_value),
        }

    elapsed = time.time() - total_start
    results = {
        "stage": "Stage156",
        "experiment": "Controlled context ablation with fixed E2 classifier",
        "status": "COMPLETED_EXPLORATORY_CONTEXT_ABLATION",
        "reference_status": "AI_ASSISTED_PROVISIONAL_NOT_HUMAN_GOLD",
        "human_gold_claim": False,
        "dataset_path": str(data_path),
        "dataset_sha256": actual_hash,
        "records": int(len(source)),
        "unique_conversations": int(source["conversation_id"].nunique()),
        "class_counts": {
            label: int(np.sum(y == label)) for label in LABELS
        },
        "classifier": {
            "features": "FeatureUnion(word TF-IDF 1-2 grams + character TF-IDF 3-5 grams)",
            "sublinear_tf": True,
            "word_max_features": 50000,
            "character_max_features": 100000,
            "logistic_regression": {
                "max_iter": 3000,
                "class_weight": "balanced",
                "solver": "lbfgs",
                "random_state": SEED,
            },
        },
        "cross_validation": {
            "method": "StratifiedGroupKFold",
            "n_splits": N_SPLITS,
            "random_state": SEED,
            "identical_splits_across_conditions": True,
            "grouped_by": "conversation_id",
            "folds": split_manifest,
        },
        "conditions": all_condition_metrics,
        "full_context_E2_reproduction_check": reproduction_check,
        "runtime_seconds": elapsed,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "limitations": [
            "Reference labels are AI-assisted provisional labels, not human gold.",
            "Only 300 records are available; minority class estimates are unstable.",
            "The next-context conditions are retrospective/offline and not causal real-time settings.",
            "No external independent test set or independent human adjudication is available.",
            "A single fixed classifier is used; this ablation does not establish that the same context effects hold for every model family.",
        ],
        "runtime_note": "Each condition independently fits its vectorizers and classifier inside each training fold.",
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    (output_dir / "stage156_metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    summary_text = [
        "# Stage156 — Context Ablation Results",
        "",
        "Reference labels: AI-assisted provisional; not human gold.",
        "",
        "| Condition | Context | Accuracy | Macro-F1 | Weighted-F1 |",
        "|---|---|---:|---:|---:|",
        *[
            f"| {row.condition} | {row.included_context} | "
            f"{row.accuracy:.4f} | {row.macro_f1:.4f} | {row.weighted_f1:.4f} |"
            for row in summary_df.itertuples(index=False)
        ],
        "",
        "## Full-context E2 reproduction check",
        "",
        json.dumps(reproduction_check, indent=2),
        "",
        "## Interpretation guardrails",
        "- Identical folds and fixed classifier are used across all four conditions.",
        "- The next-context conditions are retrospective/offline.",
        "- No human-gold or external generalization claim is supported.",
    ]
    (output_dir / "STAGE156_RESULTS.md").write_text(
        "\n".join(summary_text),
        encoding="utf-8",
    )

    # Save the executed script with the outputs.
    try:
        import shutil
        shutil.copy2(Path(__file__), output_dir / Path(__file__).name)
    except Exception as exc:
        print("Warning: could not copy script into output folder:", exc)

    print("\nSTAGE156 COMPLETED")
    print("Output directory:", output_dir)
    print(summary_df.to_string(index=False))
    print("Runtime seconds:", round(elapsed, 2))
    print("Full-context reproduction check:", json.dumps(reproduction_check, indent=2))


if __name__ == "__main__":
    main()
