
from pathlib import Path
import hashlib
import json
import random
import time
import threading

import numpy as np
import pandas as pd
import psutil
import torch

from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

BASE = Path(__file__).resolve().parent

DATA = (
    BASE / "Dialogue_Summarization" / "analysis"
    / "stage89_controlled_integration"
    / "stage89_review_master_300_AI_ASSISTED_NOT_HUMAN_GOLD.csv"
)

OUTPUT = BASE / "stage154_E5_frozen_indicbert"

EXPECTED_HASH = (
    "893404d3a27e4174b80efa138e7cf8d6"
    "de6e22b8dd18fa0012686dcc28b0ddd5"
)

MODEL_NAME = "ai4bharat/indic-bert"
SEED = 20261228
MAX_LENGTH = 256
BATCH_SIZE = 4
N_SPLITS = 5

LABELS = [
    "Proposal",
    "Acceptance",
    "Commitment",
    "Conversational Transition",
    "Other"
]

LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

set_seed(SEED)
torch.set_num_threads(2)

if OUTPUT.exists():
    raise FileExistsError(
        f"Output directory already exists: {OUTPUT}. "
        "Preserve previous experiment results."
    )

OUTPUT.mkdir(parents=True)

if not DATA.exists():
    raise FileNotFoundError(DATA)

actual_hash = hashlib.sha256(DATA.read_bytes()).hexdigest()

if actual_hash != EXPECTED_HASH:
    raise ValueError(
        f"Dataset hash mismatch. Actual: {actual_hash}"
    )

df = pd.read_csv(DATA)

required = [
    "item_id",
    "conversation_id",
    "previous_context",
    "target_message",
    "next_context",
    "function_label"
]

if not set(required).issubset(df.columns):
    raise ValueError("Required columns missing.")

if len(df) != 300:
    raise ValueError("Expected exactly 300 records.")

if df["conversation_id"].nunique() != 300:
    raise ValueError("Conversation IDs are not unique.")

if df[required].isnull().any().any():
    raise ValueError("Missing values in required columns.")

if not set(df["function_label"]).issubset(set(LABELS)):
    raise ValueError("Unexpected class labels.")

texts = [
    "[PREVIOUS] " + str(row.previous_context)
    + " [TARGET] " + str(row.target_message)
    + " [NEXT] " + str(row.next_context)
    for row in df.itertuples()
]

y = np.array([
    LABEL_TO_ID[label]
    for label in df["function_label"]
])

groups = df["conversation_id"].astype(str).to_numpy()

print("Dataset verified:", len(df))
print("Dataset SHA256:", actual_hash)
print("Class distribution:")
print(df["function_label"].value_counts())

print("\nLoading frozen IndicBERT...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    use_fast=False
)

encoder = AutoModel.from_pretrained(MODEL_NAME)
encoder.to("cpu")
encoder.eval()

for parameter in encoder.parameters():
    parameter.requires_grad = False

print("Encoder parameters:", sum(
    parameter.numel() for parameter in encoder.parameters()
))

class MemoryMonitor:
    def __init__(self):
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss
        self.stop_event = threading.Event()
        self.thread = threading.Thread(
            target=self._monitor,
            daemon=True
        )

    def _monitor(self):
        while not self.stop_event.wait(0.5):
            self.peak = max(
                self.peak,
                self.process.memory_info().rss
            )

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join()
        self.peak = max(
            self.peak,
            self.process.memory_info().rss
        )

monitor = MemoryMonitor()
monitor.start()

embedding_start = time.time()
all_embeddings = []

print("\nExtracting frozen embeddings...")

with torch.inference_mode():
    for start in range(0, len(texts), BATCH_SIZE):
        batch_texts = texts[start:start + BATCH_SIZE]

        encoded = tokenizer(
            batch_texts,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=True,
            return_tensors="pt"
        )

        outputs = encoder(**encoded)

        hidden = outputs.last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1)

        masked_hidden = hidden * mask
        summed = masked_hidden.sum(dim=1)

        token_counts = mask.sum(dim=1).clamp(min=1)

        pooled = summed / token_counts

        all_embeddings.append(
            pooled.cpu().numpy().astype(np.float32)
        )

        print(
            f"Embedded {min(start + BATCH_SIZE, len(texts))}"
            f"/{len(texts)}"
        )

embeddings = np.concatenate(all_embeddings, axis=0)

embedding_seconds = time.time() - embedding_start

if embeddings.shape[0] != len(df):
    raise RuntimeError("Embedding count does not match dataset.")

if not np.isfinite(embeddings).all():
    raise RuntimeError("Non-finite embedding values detected.")

np.save(OUTPUT / "e5_frozen_embeddings.npy", embeddings)

print("\nEmbedding shape:", embeddings.shape)
print("Embedding extraction seconds:", round(embedding_seconds, 2))

del encoder
del tokenizer
del all_embeddings

splitter = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=SEED
)

oof_predictions = np.full(len(df), -1, dtype=int)
fold_results = []
fold_assignments = np.full(len(df), -1, dtype=int)

print("\nStarting five-fold grouped evaluation...")

for fold, (train_idx, val_idx) in enumerate(
    splitter.split(embeddings, y, groups),
    start=1
):
    print(f"\nFold {fold}/{N_SPLITS}")

    train_groups = set(groups[train_idx])
    val_groups = set(groups[val_idx])

    overlap = train_groups.intersection(val_groups)

    if overlap:
        raise RuntimeError(
            f"Group leakage in fold {fold}: {len(overlap)}"
        )

    classifier = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=5000,
            solver="lbfgs",
            random_state=SEED
        ))
    ])

    classifier.fit(
        embeddings[train_idx],
        y[train_idx]
    )

    predictions = classifier.predict(
        embeddings[val_idx]
    )

    oof_predictions[val_idx] = predictions
    fold_assignments[val_idx] = fold

    accuracy = accuracy_score(y[val_idx], predictions)

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y[val_idx],
            predictions,
            labels=list(range(len(LABELS))),
            zero_division=0
        )
    )

    result = {
        "fold": fold,
        "training_records": len(train_idx),
        "validation_records": len(val_idx),
        "group_overlap": len(overlap),
        "accuracy": float(accuracy),
        "macro_f1": float(np.mean(f1)),
        "weighted_f1": float(np.average(f1, weights=support))
    }

    fold_results.append(result)

    print("Accuracy:", round(accuracy, 4))
    print("Macro-F1:", round(result["macro_f1"], 4))
    print("Weighted-F1:", round(result["weighted_f1"], 4))

monitor.stop()

if np.any(oof_predictions < 0):
    raise RuntimeError("Some records have no OOF prediction.")

accuracy = accuracy_score(y, oof_predictions)

precision, recall, f1, support = (
    precision_recall_fscore_support(
        y,
        oof_predictions,
        labels=list(range(len(LABELS))),
        zero_division=0
    )
)

macro_f1 = float(np.mean(f1))
weighted_f1 = float(np.average(f1, weights=support))

cm = confusion_matrix(
    y,
    oof_predictions,
    labels=list(range(len(LABELS)))
)

prediction_df = df[
    ["item_id", "conversation_id", "function_label"]
].copy()

prediction_df["predicted_label"] = [
    LABELS[p] for p in oof_predictions
]

prediction_df["fold"] = fold_assignments

prediction_df["correct"] = (
    prediction_df["function_label"]
    == prediction_df["predicted_label"]
)

prediction_df.to_csv(
    OUTPUT / "e5_oof_predictions.csv",
    index=False
)

pd.DataFrame(
    cm,
    index=LABELS,
    columns=LABELS
).to_csv(
    OUTPUT / "e5_confusion_matrix.csv"
)

report = classification_report(
    y,
    oof_predictions,
    labels=list(range(len(LABELS))),
    target_names=LABELS,
    zero_division=0
)

(OUTPUT / "e5_classification_report.txt").write_text(
    report,
    encoding="utf-8"
)

metrics = {
    "experiment": "Stage154 E5 Frozen IndicBERT Embeddings",
    "model": MODEL_NAME,
    "dataset_sha256": actual_hash,
    "reference_status": "PROVISIONAL_NOT_HUMAN_GOLD",
    "task": "five_class_classification",
    "seed": SEED,
    "folds": N_SPLITS,
    "max_length": MAX_LENGTH,
    "batch_size": BATCH_SIZE,
    "pooling": "attention_mask_mean_pooling",
    "classifier": "StandardScaler + LogisticRegression",
    "class_weight": "balanced",
    "encoder_frozen": True,
    "embedding_shape": list(embeddings.shape),
    "embedding_extraction_seconds": embedding_seconds,
    "accuracy": float(accuracy),
    "macro_f1": macro_f1,
    "weighted_f1": weighted_f1,
    "per_class": {
        LABELS[i]: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i])
        }
        for i in range(len(LABELS))
    },
    "fold_results": fold_results,
    "peak_process_rss_bytes": monitor.peak,
    "device": "cpu",
    "status": "FIVE_FOLD_OOF_COMPLETED"
}

with open(
    OUTPUT / "e5_metrics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metrics, file, indent=4)

print("\nFINAL E5 RESULTS")
print("Accuracy:", round(accuracy, 4))
print("Macro-F1:", round(macro_f1, 4))
print("Weighted-F1:", round(weighted_f1, 4))
print("Embedding extraction minutes:", round(embedding_seconds / 60, 2))
print("Peak process RAM MB:", round(monitor.peak / 1024**2, 2))
print("\n", report)
print("\nFOLD RESULTS")

for result in fold_results:
    print(result)

print("\nE5 EXPERIMENT COMPLETED")
print("Output directory:", OUTPUT)
