import time
import torch
from transformers import AutoTokenizer, AutoModel

MODEL_NAME = "ai4bharat/indic-bert"

print("Loading tokenizer...")
start = time.time()

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    use_fast=False,
    keep_accents=True
)

print("Loading model...")
model = AutoModel.from_pretrained(MODEL_NAME)
model.eval()

sample = (
    "[PREVIOUS] kal humne project discuss kiya tha. "
    "[TARGET] chalo aaj iska implementation start karte hain. "
    "[NEXT] haan, main ready hoon."
)

inputs = tokenizer(
    sample,
    return_tensors="pt",
    truncation=True,
    max_length=256
)

with torch.no_grad():
    outputs = model(**inputs)

print("Model:", MODEL_NAME)
print("Hidden state shape:", outputs.last_hidden_state.shape)
print("Parameter count:", sum(p.numel() for p in model.parameters()))
print("Device:", next(model.parameters()).device)
print("Elapsed seconds:", round(time.time() - start, 2))
print("E4 smoke test completed successfully.")