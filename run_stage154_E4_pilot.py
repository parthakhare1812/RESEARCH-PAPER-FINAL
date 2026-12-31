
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
    AutoModelForSequenceClassification
)

BASE = Path(__file__).resolve().parent

DATA = (
    BASE
    / "Dialogue_Summarization"
    / "analysis"
    / "stage89_controlled_integration"
    / "stage89_review_master_300_AI_ASSISTED_NOT_HUMAN_GOLD.csv"
)

OUTPUT = BASE / "stage154_E4_pilot"

EXPECTED_HASH = (
    "893404d3a27e4174b80efa138e7cf8d6"
    "de6e22b8dd18fa0012686dcc28b0ddd5"
)

MODEL_NAME = "ai4bharat/indic-bert"
SEED = 20261228
MAX_LENGTH = 256
BATCH_SIZE = 4
EPOCHS = 1
LEARNING_RATE = 2e-5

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
        "Preserve existing results and choose a new directory."
    )

OUTPUT.mkdir(parents=True)

if not DATA.exists():
    raise FileNotFoundError(DATA)

actual_hash = hashlib.sha256(DATA.read_bytes()).hexdigest()

if actual_hash != EXPECTED_HASH:
    raise ValueError(
        f"Dataset hash mismatch.\n"
        f"Expected: {EXPECTED_HASH}\n"
        f"Actual: {actual_hash}"
    )

df = pd.read_csv(DATA)

required = {
    "item_id",
    "conversation_id",
    "previous_context",
    "target_message",
    "next_context",
    "function_label"
}

if not required.issubset(df.columns):
    raise ValueError("Required columns are missing.")

if len(df) != 300:
    raise ValueError(f"Expected 300 rows, found {len(df)}.")

if df["conversation_id"].nunique() != 300:
    raise ValueError("Conversation IDs are not unique.")

if df[list(required)].isnull().any().any():
    raise ValueError("Missing values detected in required columns.")

if not set(df["function_label"]).issubset(set(LABELS)):
    raise ValueError("Unexpected class labels detected.")

texts = (
    "[PREVIOUS] " + df["previous_context"].astype(str)
    + " [TARGET] " + df["target_message"].astype(str)
    + " [NEXT] " + df["next_context"].astype(str)
).tolist()

y = np.array(
    [LABEL_TO_ID[label] for label in df["function_label"]]
)

groups = df["conversation_id"].astype(str).to_numpy()

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

train_idx, val_idx = next(
    splitter.split(texts, y, groups)
)

train_groups = set(groups[train_idx])
val_groups = set(groups[val_idx])

if train_groups.intersection(val_groups):
    raise RuntimeError("Group leakage detected.")

print("Training records:", len(train_idx))
print("Validation records:", len(val_idx))
print("Group overlap:", len(train_groups.intersection(val_groups)))

class DialogueDataset(Dataset):
    def __init__(self, indices, tokenizer):
        self.indices = indices
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        idx = self.indices[position]

        encoded = self.tokenizer(
            texts[idx],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(y[idx], dtype=torch.long)
        }

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    use_fast=False
)

print("Loading classification model...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(LABELS),
    id2label={i: label for i, label in enumerate(LABELS)},
    label2id=LABEL_TO_ID
)

model.to("cpu")

train_dataset = DialogueDataset(train_idx, tokenizer)
val_dataset = DialogueDataset(val_idx, tokenizer)

generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    generator=generator
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

train_counts = np.bincount(
    y[train_idx],
    minlength=len(LABELS)
)

class_weights = len(train_idx) / (
    len(LABELS) * np.maximum(train_counts, 1)
)

criterion = CrossEntropyLoss(
    weight=torch.tensor(class_weights, dtype=torch.float32)
)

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

start_time = time.time()
model.train()

losses = []

print("Starting one-epoch CPU training...")

for batch_number, batch in enumerate(train_loader, start=1):
    optimizer.zero_grad(set_to_none=True)

    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"]
    )

    loss = criterion(outputs.logits, batch["labels"])
    loss.backward()
    optimizer.step()

    losses.append(loss.item())

    if batch_number % 5 == 0:
        print(
            f"Batch {batch_number}/{len(train_loader)} "
            f"Loss: {loss.item():.4f}"
        )

training_seconds = time.time() - start_time

print("Training completed. Starting validation...")

model.eval()

predictions = []
actual = []

validation_start = time.time()

with torch.no_grad():
    for batch in val_loader:
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"]
        )

        predictions.extend(
            outputs.logits.argmax(dim=1).cpu().numpy()
        )

        actual.extend(batch["labels"].cpu().numpy())

validation_seconds = time.time() - validation_start

monitor_stop.set()
monitor.join()

accuracy = accuracy_score(actual, predictions)

precision, recall, f1, support = (
    precision_recall_fscore_support(
        actual,
        predictions,
        labels=list(range(len(LABELS))),
        zero_division=0
    )
)

macro_f1 = float(np.mean(f1))
weighted_f1 = float(
    np.average(f1, weights=support)
)

cm = confusion_matrix(
    actual,
    predictions,
    labels=list(range(len(LABELS)))
)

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
    OUTPUT / "e4_pilot_predictions.csv",
    index=False
)

pd.DataFrame(
    cm,
    index=LABELS,
    columns=LABELS
).to_csv(OUTPUT / "e4_pilot_confusion_matrix.csv")

metrics = {
    "experiment": "Stage154 E4 IndicBERT pilot",
    "model": MODEL_NAME,
    "dataset": str(DATA),
    "dataset_sha256": actual_hash,
    "reference_status": "PROVISIONAL_NOT_HUMAN_GOLD",
    "task": "five_class_classification",
    "seed": SEED,
    "max_length": MAX_LENGTH,
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "learning_rate": LEARNING_RATE,
    "fold": 1,
    "training_records": len(train_idx),
    "validation_records": len(val_idx),
    "group_overlap": len(train_groups.intersection(val_groups)),
    "class_labels": LABELS,
    "class_distribution_training": {
        LABELS[i]: int(train_counts[i])
        for i in range(len(LABELS))
    },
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
    "mean_training_loss": float(np.mean(losses)),
    "training_seconds": training_seconds,
    "validation_seconds": validation_seconds,
    "peak_process_rss_bytes": peak_memory[0],
    "device": "cpu",
    "status": "ONE_FOLD_ONE_EPOCH_FEASIBILITY_PILOT"
}

with open(
    OUTPUT / "e4_pilot_metrics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metrics, file, indent=4)

report = classification_report(
    actual,
    predictions,
    labels=list(range(len(LABELS))),
    target_names=LABELS,
    zero_division=0
)

(OUTPUT / "e4_pilot_classification_report.txt").write_text(
    report,
    encoding="utf-8"
)

print("\nPILOT RESULTS")
print("Accuracy:", round(accuracy, 4))
print("Macro-F1:", round(macro_f1, 4))
print("Weighted-F1:", round(weighted_f1, 4))
print("Mean training loss:", round(float(np.mean(losses)), 4))
print("Training seconds:", round(training_seconds, 2))
print("Validation seconds:", round(validation_seconds, 2))
print("Peak process RSS MB:", round(peak_memory[0] / 1024**2, 2))
print("\n", report)
print("\nPILOT COMPLETED")
print("Outputs:", OUTPUT)
