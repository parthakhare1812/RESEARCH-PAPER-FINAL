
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

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

from torch.utils.data import Dataset, DataLoader
from torch.nn import CrossEntropyLoss
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding
)

BASE = Path(__file__).resolve().parent

DATA = (
    BASE / "Dialogue_Summarization" / "analysis"
    / "stage89_controlled_integration"
    / "stage89_review_master_300_AI_ASSISTED_NOT_HUMAN_GOLD.csv"
)

OUTPUT = BASE / "stage154_E4_diagnostic_lr1e5_3epoch_dynamicpadding"

EXPECTED_HASH = (
    "893404d3a27e4174b80efa138e7cf8d6"
    "de6e22b8dd18fa0012686dcc28b0ddd5"
)

MODEL_NAME = "ai4bharat/indic-bert"
SEED = 20261228
MAX_LENGTH = 256
BATCH_SIZE = 4
EPOCHS = 3
LEARNING_RATE = 1e-5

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
        f"Output already exists: {OUTPUT}. "
        "Do not overwrite previous experiment results."
    )

OUTPUT.mkdir(parents=True)

if not DATA.exists():
    raise FileNotFoundError(DATA)

actual_hash = hashlib.sha256(DATA.read_bytes()).hexdigest()

if actual_hash != EXPECTED_HASH:
    raise ValueError(
        f"Dataset hash mismatch: {actual_hash}"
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
    raise ValueError("Expected exactly 300 rows.")

if df["conversation_id"].nunique() != 300:
    raise ValueError("Conversation IDs are not unique.")

if df[required].isnull().any().any():
    raise ValueError("Missing required values.")

if not set(df["function_label"]).issubset(set(LABELS)):
    raise ValueError("Unexpected labels detected.")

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

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

train_idx, val_idx = next(
    splitter.split(texts, y, groups)
)

if set(groups[train_idx]) & set(groups[val_idx]):
    raise RuntimeError("Group leakage detected.")

print("Training records:", len(train_idx))
print("Validation records:", len(val_idx))
print("Group overlap: 0")

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    use_fast=False
)

class DialogueDataset(Dataset):
    def __init__(self, indices):
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        idx = self.indices[position]

        encoded = tokenizer(
            texts[idx],
            truncation=True,
            max_length=MAX_LENGTH
        )

        encoded["labels"] = int(y[idx])
        return encoded

collator = DataCollatorWithPadding(
    tokenizer=tokenizer,
    padding=True,
    return_tensors="pt"
)

train_dataset = DialogueDataset(train_idx)
val_dataset = DialogueDataset(val_idx)

generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    generator=generator,
    collate_fn=collator
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    collate_fn=collator
)

train_counts = np.bincount(
    y[train_idx],
    minlength=len(LABELS)
)

class_weights = len(train_idx) / (
    len(LABELS) * np.maximum(train_counts, 1)
)

criterion = CrossEntropyLoss(
    weight=torch.tensor(
        class_weights,
        dtype=torch.float32
    )
)

print("Loading classification model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(LABELS),
    id2label={i: label for i, label in enumerate(LABELS)},
    label2id=LABEL_TO_ID
)

model.to("cpu")

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.01
)

process = psutil.Process()
peak_memory = [process.memory_info().rss]
monitor_stop = threading.Event()

def monitor_memory():
    while not monitor_stop.wait(0.5):
        peak_memory[0] = max(
            peak_memory[0],
            process.memory_info().rss
        )

monitor = threading.Thread(
    target=monitor_memory,
    daemon=True
)
monitor.start()

def evaluate():
    model.eval()

    predictions = []
    actual = []

    start = time.time()

    with torch.no_grad():
        for batch in val_loader:
            labels = batch.pop("labels")

            outputs = model(**batch)

            predictions.extend(
                outputs.logits.argmax(dim=1).cpu().numpy()
            )

            actual.extend(labels.cpu().numpy())

    elapsed = time.time() - start

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            actual,
            predictions,
            labels=list(range(len(LABELS))),
            zero_division=0
        )
    )

    result = {
        "accuracy": float(
            accuracy_score(actual, predictions)
        ),
        "macro_f1": float(np.mean(f1)),
        "weighted_f1": float(
            np.average(f1, weights=support)
        ),
        "validation_seconds": elapsed,
        "per_class": {
            LABELS[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i])
            }
            for i in range(len(LABELS))
        }
    }

    return result, predictions, actual

epoch_results = []
overall_start = time.time()

for epoch in range(1, EPOCHS + 1):
    print(f"\nStarting epoch {epoch}/{EPOCHS}")

    model.train()
    epoch_losses = []
    epoch_start = time.time()

    for batch_number, batch in enumerate(
        train_loader, start=1
    ):
        labels = batch.pop("labels")

        optimizer.zero_grad(set_to_none=True)

        outputs = model(**batch)

        loss = criterion(outputs.logits, labels)
        loss.backward()
        optimizer.step()

        epoch_losses.append(loss.item())

        if batch_number % 10 == 0:
            print(
                f"Epoch {epoch}, "
                f"Batch {batch_number}/{len(train_loader)}, "
                f"Loss: {loss.item():.4f}"
            )

    training_seconds = time.time() - epoch_start

    result, predictions, actual = evaluate()

    result["epoch"] = epoch
    result["mean_training_loss"] = float(
        np.mean(epoch_losses)
    )
    result["training_seconds"] = training_seconds

    epoch_results.append(result)

    prediction_df = df.iloc[val_idx][
        ["item_id", "conversation_id", "function_label"]
    ].copy()

    prediction_df["predicted_label"] = [
        LABELS[p] for p in predictions
    ]

    prediction_df["correct"] = (
        prediction_df["function_label"]
        == prediction_df["predicted_label"]
    )

    prediction_df.to_csv(
        OUTPUT / f"e4_epoch_{epoch}_predictions.csv",
        index=False
    )

    cm = confusion_matrix(
        actual,
        predictions,
        labels=list(range(len(LABELS)))
    )

    pd.DataFrame(
        cm,
        index=LABELS,
        columns=LABELS
    ).to_csv(
        OUTPUT / f"e4_epoch_{epoch}_confusion_matrix.csv"
    )

    report = classification_report(
        actual,
        predictions,
        labels=list(range(len(LABELS))),
        target_names=LABELS,
        zero_division=0
    )

    (OUTPUT / f"e4_epoch_{epoch}_report.txt").write_text(
        report,
        encoding="utf-8"
    )

    print(f"\nEPOCH {epoch} RESULTS")
    print("Training loss:", round(result["mean_training_loss"], 4))
    print("Accuracy:", round(result["accuracy"], 4))
    print("Macro-F1:", round(result["macro_f1"], 4))
    print("Weighted-F1:", round(result["weighted_f1"], 4))
    print("Training seconds:", round(training_seconds, 2))
    print("Validation seconds:", round(result["validation_seconds"], 2))
    print(report)

monitor_stop.set()
monitor.join()

total_seconds = time.time() - overall_start

final_results = {
    "experiment": "Stage154 E4 controlled diagnostic",
    "model": MODEL_NAME,
    "dataset_sha256": actual_hash,
    "reference_status": "PROVISIONAL_NOT_HUMAN_GOLD",
    "task": "five_class_classification",
    "seed": SEED,
    "fold": 1,
    "training_records": len(train_idx),
    "validation_records": len(val_idx),
    "group_overlap": 0,
    "max_length": MAX_LENGTH,
    "padding": "dynamic_batch_padding",
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "learning_rate": LEARNING_RATE,
    "weight_decay": 0.01,
    "training_class_distribution": {
        LABELS[i]: int(train_counts[i])
        for i in range(len(LABELS))
    },
    "device": "cpu",
    "total_seconds": total_seconds,
    "peak_process_rss_bytes": peak_memory[0],
    "epoch_results": epoch_results,
    "status": "CONTROLLED_DIAGNOSTIC_COMPLETED"
}

with open(
    OUTPUT / "e4_diagnostic_metrics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(final_results, file, indent=4)

print("\nDIAGNOSTIC COMPLETED")
print("Total minutes:", round(total_seconds / 60, 2))
print("Peak RAM MB:", round(peak_memory[0] / 1024**2, 2))
print("Output directory:", OUTPUT)
