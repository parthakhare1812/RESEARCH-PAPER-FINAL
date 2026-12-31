#!/usr/bin/env python
"""
Stage154 E4 — IndicBERT full five-fold grouped cross-validation.

This script preserves the earlier pilot/diagnostic outputs by writing to a new,
non-existing output directory. It uses the Stage89 AI-assisted provisional
reference labels; results are NOT human-gold performance.

Protocol:
- Model: ai4bharat/indic-bert
- Five-class sequence classification
- Five-fold StratifiedGroupKFold by conversation_id
- Context: previous + target + next message, with explicit markers
- Dynamic padding, max length 256, batch size 4
- Three epochs per fold; final-epoch predictions are used for OOF metrics
- Learning rate 1e-5, weight decay 0.01
- CPU, two PyTorch threads
- Each fold starts from a fresh pretrained model and optimizer
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import shutil
import sys
import time
import threading
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import psutil
import sklearn
import torch
import transformers
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
)

# ---------------------------------------------------------------------------
# Paths and fixed experiment configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = (
    PROJECT_ROOT
    / "Dialogue_Summarization"
    / "analysis"
    / "stage89_controlled_integration"
    / "stage89_review_master_300_AI_ASSISTED_NOT_HUMAN_GOLD.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "stage154_E4_full_5fold_3epoch_dynamicpadding_RERUN01"

EXPECTED_DATA_SHA256 = "893404d3a27e4174b80efa138e7cf8d6de6e22b8dd18fa0012686dcc28b0ddd5"
MODEL_NAME = "ai4bharat/indic-bert"
SEED = 20261228
N_SPLITS = 5
MAX_LENGTH = 256
BATCH_SIZE = 4
EPOCHS = 3
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 0.01
NUM_THREADS = 2

LABELS = [
    "Proposal",
    "Acceptance",
    "Commitment",
    "Conversational Transition",
    "Other",
]
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}
ID_TO_LABEL = {i: label for label, i in LABEL_TO_ID.items()}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def first_existing_column(df: pd.DataFrame, candidates: list[str], required=True):
    for name in candidates:
        if name in df.columns:
            return name
    if required:
        raise ValueError(
            f"Could not find any of these required columns: {candidates}\n"
            f"Available columns: {list(df.columns)}"
        )
    return None


def clean_text(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def make_context(row, previous_col, target_col, next_col) -> str:
    previous = clean_text(row[previous_col]) if previous_col else ""
    target = clean_text(row[target_col])
    following = clean_text(row[next_col]) if next_col else ""
    return (
        f"[PREVIOUS] {previous} "
        f"[TARGET] {target} "
        f"[NEXT] {following}"
    ).strip()


class ConversationDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False,
        )
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: torch.tensor(value[idx], dtype=torch.long)
                for key, value in self.encodings.items()}
        item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return item


class PeakMemoryMonitor:
    def __init__(self):
        self.process = psutil.Process(os.getpid())
        self.peak = 0
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop_event.is_set():
            try:
                self.peak = max(self.peak, self.process.memory_info().rss)
            except Exception:
                pass
            self.stop_event.wait(0.5)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=2)
        try:
            self.peak = max(self.peak, self.process.memory_info().rss)
        except Exception:
            pass
        return self.peak


def calculate_metrics(y_true, y_pred):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(len(LABELS))),
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(np.mean(f1)),
        "weighted_f1": float(
            precision_recall_fscore_support(
                y_true, y_pred, labels=list(range(len(LABELS))),
                average="weighted", zero_division=0
            )[2]
        ),
        "per_class": {
            LABELS[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i in range(len(LABELS))
        },
    }


def main():
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists; refusing to overwrite: {OUTPUT_DIR}"
        )
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    actual_hash = sha256_file(DATA_PATH)
    if actual_hash.lower() != EXPECTED_DATA_SHA256.lower():
        raise ValueError(
            "Dataset SHA-256 does not match the verified Stage89 file.\n"
            f"Expected: {EXPECTED_DATA_SHA256}\nActual:   {actual_hash}\n"
            "Stop here; do not run on a different or modified dataset."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    start_time = time.time()
    memory_monitor = PeakMemoryMonitor()
    memory_monitor.start()

    try:
        df = pd.read_csv(DATA_PATH)
        if len(df) != 300:
            raise ValueError(f"Expected 300 rows; found {len(df)}")

        id_col = first_existing_column(
            df, ["validation_id", "item_id", "record_id"]
        )
        group_col = first_existing_column(
            df, ["conversation_id"]
        )
        target_col = first_existing_column(
            df, ["target_message", "message", "target_text"]
        )
        label_col = first_existing_column(
            df, ["function_label", "gold_label", "label", "reference_label"]
        )
        previous_col = first_existing_column(
            df, ["previous_message", "previous_context", "prev_message"],
            required=False,
        )
        next_col = first_existing_column(
            df, ["next_message", "next_context", "following_message"],
            required=False,
        )

        if df[id_col].isna().any() or df[id_col].duplicated().any():
            raise ValueError("Validation/item IDs must be present and unique.")
        if df[group_col].isna().any():
            raise ValueError("conversation_id contains missing values.")
        if df[target_col].isna().any():
            raise ValueError("Target message contains missing values.")

        unexpected = sorted(set(df[label_col].dropna().astype(str)) - set(LABELS))
        if unexpected:
            raise ValueError(f"Unexpected labels found: {unexpected}")
        if df[label_col].isna().any():
            raise ValueError("Reference labels contain missing values.")

        texts = [
            make_context(row, previous_col, target_col, next_col)
            for _, row in df.iterrows()
        ]
        y = np.array([LABEL_TO_ID[str(v)] for v in df[label_col]], dtype=int)
        groups = df[group_col].astype(str).to_numpy()

        class_counts = {
            label: int((df[label_col] == label).sum()) for label in LABELS
        }
        if min(class_counts.values()) < N_SPLITS:
            raise ValueError(
                "At least one class has fewer records than folds; "
                f"cannot safely run the requested stratified protocol: {class_counts}"
            )

        torch.manual_seed(SEED)
        np.random.seed(SEED)
        torch.set_num_threads(NUM_THREADS)
        device = torch.device("cpu")

        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        collator = DataCollatorWithPadding(tokenizer=tokenizer)

        splitter = StratifiedGroupKFold(
            n_splits=N_SPLITS, shuffle=True, random_state=SEED
        )

        oof_pred = np.full(len(df), -1, dtype=int)
        oof_fold = np.full(len(df), -1, dtype=int)
        validation_appearances = np.zeros(len(df), dtype=int)
        fold_results = []

        for fold_number, (train_idx, val_idx) in enumerate(
            splitter.split(texts, y, groups), start=1
        ):
            fold_seed = SEED + fold_number
            random_state = np.random.RandomState(fold_seed)
            torch.manual_seed(fold_seed)

            train_groups = set(groups[train_idx])
            val_groups = set(groups[val_idx])
            overlap = sorted(train_groups.intersection(val_groups))
            if overlap:
                raise RuntimeError(
                    f"Fold {fold_number} has group leakage: {overlap[:10]}"
                )

            validation_appearances[val_idx] += 1
            train_labels = y[train_idx]

            train_ds = ConversationDataset(
                [texts[i] for i in train_idx], train_labels, tokenizer
            )
            val_ds = ConversationDataset(
                [texts[i] for i in val_idx], y[val_idx], tokenizer
            )

            generator = torch.Generator()
            generator.manual_seed(fold_seed)
            train_loader = DataLoader(
                train_ds,
                batch_size=BATCH_SIZE,
                shuffle=True,
                collate_fn=collator,
                generator=generator,
                num_workers=0,
            )
            val_loader = DataLoader(
                val_ds,
                batch_size=BATCH_SIZE,
                shuffle=False,
                collate_fn=collator,
                num_workers=0,
            )

            model = AutoModelForSequenceClassification.from_pretrained(
                MODEL_NAME,
                num_labels=len(LABELS),
                id2label=ID_TO_LABEL,
                label2id=LABEL_TO_ID,
            ).to(device)

            counts = np.bincount(train_labels, minlength=len(LABELS))
            weights = len(train_labels) / (
                len(LABELS) * np.maximum(counts, 1)
            )
            class_weights = torch.tensor(
                weights, dtype=torch.float32, device=device
            )
            loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=LEARNING_RATE,
                weight_decay=WEIGHT_DECAY,
            )

            epoch_history = []
            final_fold_predictions = None

            for epoch in range(1, EPOCHS + 1):
                model.train()
                total_loss = 0.0
                train_batches = 0

                for batch in train_loader:
                    batch = {k: v.to(device) for k, v in batch.items()}
                    labels_batch = batch.pop("labels")
                    optimizer.zero_grad(set_to_none=True)
                    outputs = model(**batch)
                    loss = loss_fn(outputs.logits, labels_batch)
                    loss.backward()
                    optimizer.step()
                    total_loss += float(loss.item())
                    train_batches += 1

                model.eval()
                epoch_preds = []
                epoch_true = []
                with torch.no_grad():
                    for batch in val_loader:
                        batch = {k: v.to(device) for k, v in batch.items()}
                        labels_batch = batch.pop("labels")
                        outputs = model(**batch)
                        predictions = torch.argmax(
                            outputs.logits, dim=1
                        ).cpu().numpy()
                        epoch_preds.extend(predictions.tolist())
                        epoch_true.extend(labels_batch.cpu().numpy().tolist())

                epoch_metrics = calculate_metrics(epoch_true, epoch_preds)
                epoch_metrics.update({
                    "epoch": epoch,
                    "mean_training_loss": (
                        total_loss / train_batches if train_batches else None
                    ),
                })
                epoch_history.append(epoch_metrics)
                final_fold_predictions = np.array(epoch_preds, dtype=int)

                print(
                    f"Fold {fold_number}/{N_SPLITS} | "
                    f"Epoch {epoch}/{EPOCHS} | "
                    f"Accuracy {epoch_metrics['accuracy']:.4f} | "
                    f"Macro-F1 {epoch_metrics['macro_f1']:.4f}",
                    flush=True,
                )

            if final_fold_predictions is None or len(final_fold_predictions) != len(val_idx):
                raise RuntimeError(f"Fold {fold_number}: prediction count mismatch.")

            oof_pred[val_idx] = final_fold_predictions
            oof_fold[val_idx] = fold_number

            fold_results.append({
                "fold": fold_number,
                "train_rows": int(len(train_idx)),
                "validation_rows": int(len(val_idx)),
                "train_group_count": int(len(train_groups)),
                "validation_group_count": int(len(val_groups)),
                "group_overlap_count": int(len(overlap)),
                "train_class_counts": {
                    LABELS[i]: int(counts[i]) for i in range(len(LABELS))
                },
                "validation_class_counts": {
                    LABELS[i]: int((y[val_idx] == i).sum())
                    for i in range(len(LABELS))
                },
                "epoch_history": epoch_history,
                "prediction_epoch": EPOCHS,
            })

            del model, optimizer, train_loader, val_loader, train_ds, val_ds
            if hasattr(torch, "clear_autocast_cache"):
                torch.clear_autocast_cache()

        if not np.all(validation_appearances == 1):
            raise RuntimeError(
                "Each record must appear in exactly one validation fold."
            )
        if np.any(oof_pred < 0) or np.any(oof_fold < 1):
            raise RuntimeError("OOF predictions are incomplete.")

        overall = calculate_metrics(y, oof_pred)
        cm = confusion_matrix(y, oof_pred, labels=list(range(len(LABELS))))
        report = classification_report(
            y,
            oof_pred,
            labels=list(range(len(LABELS))),
            target_names=LABELS,
            zero_division=0,
            output_dict=True,
        )

        predictions_df = pd.DataFrame({
            "validation_id": df[id_col].astype(str),
            "conversation_id": df[group_col].astype(str),
            "reference_label": df[label_col].astype(str),
            "predicted_label": [ID_TO_LABEL[int(v)] for v in oof_pred],
            "fold": oof_fold,
            "correct": (y == oof_pred),
        })
        predictions_df.to_csv(
            OUTPUT_DIR / "stage154_E4_oof_predictions.csv", index=False
        )

        pd.DataFrame(
            cm,
            index=[f"actual_{label}" for label in LABELS],
            columns=[f"predicted_{label}" for label in LABELS],
        ).to_csv(OUTPUT_DIR / "stage154_E4_confusion_matrix.csv")

        with (OUTPUT_DIR / "stage154_E4_classification_report.json").open(
            "w", encoding="utf-8"
        ) as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        elapsed = time.time() - start_time
        peak_memory = memory_monitor.stop()

        metrics = {
            "stage": "Stage154 E4",
            "experiment": "IndicBERT full five-fold grouped cross-validation",
            "status": "COMPLETED_EXPLORATORY_5FOLD_GROUPED_CV_PROVISIONAL_REFERENCE",
            "reference_status": "AI_ASSISTED_PROVISIONAL_NOT_HUMAN_GOLD",
            "human_gold_claim": False,
            "dataset_path": str(DATA_PATH),
            "dataset_sha256": actual_hash,
            "rows": int(len(df)),
            "unique_conversations": int(df[group_col].nunique()),
            "class_counts": class_counts,
            "model": MODEL_NAME,
            "task": "five-class classification",
            "context_columns": {
                "previous": previous_col,
                "target": target_col,
                "next": next_col,
            },
            "protocol": {
                "splitter": "StratifiedGroupKFold",
                "n_splits": N_SPLITS,
                "seed": SEED,
                "fold_seed_rule": "SEED + fold_number",
                "max_length": MAX_LENGTH,
                "batch_size": BATCH_SIZE,
                "epochs_per_fold": EPOCHS,
                "prediction_epoch": EPOCHS,
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "dynamic_padding": True,
                "class_weighting": "inverse-frequency weights from training fold",
                "device": str(device),
                "torch_threads": NUM_THREADS,
                "group_overlap_total": 0,
                "each_record_validated_once": True,
            },
            "overall_oof_metrics": overall,
            "fold_results": fold_results,
            "runtime_seconds": float(elapsed),
            "peak_process_rss_bytes": int(peak_memory),
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "scikit_learn": sklearn.__version__,
                "pandas": pd.__version__,
                "numpy": np.__version__,
            },
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "interpretation_limitations": [
                "The 300 reference labels are AI-assisted provisional labels, not human gold.",
                "This is exploratory grouped cross-validation on a small dataset.",
                "Minority classes have small support; fold-level scores may be unstable.",
                "No independent external test set or human adjudication is available.",
                "The model was evaluated against the provisional reference, not independently validated semantics.",
            ],
        }

        with (OUTPUT_DIR / "stage154_E4_metrics.json").open(
            "w", encoding="utf-8"
        ) as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)

        with (OUTPUT_DIR / "README_STAGE154_E4_FULL_5FOLD.md").open(
            "w", encoding="utf-8"
        ) as f:
            f.write(
                "# Stage154 E4 — IndicBERT full five-fold experiment\n\n"
                "Status: completed exploratory grouped cross-validation against "
                "AI-assisted provisional labels (not human gold).\n\n"
                "The experiment uses five StratifiedGroupKFold folds, dynamic "
                "padding, max length 256, batch size 4, three epochs per fold, "
                "learning rate 1e-5 and weight decay 0.01. The final epoch is "
                "used for each fold's out-of-fold predictions. Every record "
                "must be evaluated exactly once and no conversation group may "
                "overlap between training and validation within a fold.\n\n"
                "See `stage154_E4_metrics.json`, `stage154_E4_oof_predictions.csv`, "
                "and `stage154_E4_confusion_matrix.csv` for results.\n\n"
                "Do not describe these results as human-gold performance or "
                "independent semantic validation.\n"
            )

        # Copy the executed script into the experiment folder for reproducibility.
        try:
            shutil.copy2(Path(__file__), OUTPUT_DIR / Path(__file__).name)
        except Exception as exc:
            print(f"Warning: could not copy script into output folder: {exc}")

        manifest = {
            "stage": "Stage154 E4",
            "output_directory": str(OUTPUT_DIR),
            "files": sorted(p.name for p in OUTPUT_DIR.iterdir() if p.is_file()),
            "dataset_sha256": actual_hash,
            "status": metrics["status"],
            "created_utc": metrics["created_utc"],
        }
        with (OUTPUT_DIR / "stage154_E4_manifest.json").open(
            "w", encoding="utf-8"
        ) as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

        print("\nFULL FIVE-FOLD RUN COMPLETED", flush=True)
        print(f"Output: {OUTPUT_DIR}", flush=True)
        print(f"Accuracy: {overall['accuracy']:.4f}", flush=True)
        print(f"Macro-F1: {overall['macro_f1']:.4f}", flush=True)
        print(f"Weighted-F1: {overall['weighted_f1']:.4f}", flush=True)
        print(f"Runtime seconds: {elapsed:.1f}", flush=True)
        print(f"Peak process RSS bytes: {peak_memory}", flush=True)

    finally:
        if memory_monitor.thread.is_alive():
            memory_monitor.stop()


if __name__ == "__main__":
    main()
