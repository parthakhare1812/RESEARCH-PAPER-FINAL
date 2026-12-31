# Hinglish Dialogue Summarization and Proposal-Function Research

This repository contains research scripts for analyzing Hinglish conversations,
summarizing dialogue locally, and studying context-aware identification of
proposal-related conversational functions. It preserves successive exploratory
analysis and experiment scripts; it is not a packaged application or a
standalone, fully reproducible research release.

## Research objectives

- Describe dialogue length, turn structure, and Hindi/Latin script use.
- Explore local summarization and translation workflows.
- Develop and compare message-level features and proposal-function classifiers.
- Audit sampling, validation, experiment artifacts, and reproducibility limits.

The function labels and reference labels used in parts of this work are
**AI-assisted and provisional**. Independent human annotation and adjudication
remain pending; no human-gold performance or completed adjudication is claimed
by this repository.

## Repository architecture

- Root `analyze_*.py`, `inspect_*.py`, `create_*.py`, `evaluate_*.py`, and
  `run_*.py` files: historical analysis, sampling, evaluation, and experiment
  implementations. Versioned scripts are retained as research history.
- `Dialogue_Summarization/`: earlier project scripts and model configuration.
- `Dialogue_Summarization/models/Modelfile`: Ollama model recipe. The referenced
  GGUF weight file is not included.
- `test_*.py`: focused checks and integration-oriented scripts. Some require
  local models or research data.
- `stage40_source_extractor.py`, `stage67_reproducibility_audit.py`, and other
  Stage-named Python files: audit/reproducibility utilities. Their inputs are
  not bundled.

Local-only directories such as `Dialogue_Summarization/data/`,
`Dialogue_Summarization/analysis/`, `processed/`, `silver_summaries/`, model
weights, annotation spreadsheets, and experiment outputs are intentionally
excluded from Git. Internal Stage 40/Stage 101 history and V5.5.8.8 audit
material is also retained locally but excluded from staging.

## Setup

There is no repository-wide dependency lockfile or single environment
definition. Use an isolated Python environment and install only the
dependencies needed by the selected script; imports vary across the historical
scripts (for example, data-analysis, machine-learning, transformer, and local
model tools). Check the imports and any script-specific requirements before
running it. Do not run experiment or test scripts blindly: some perform model
inference, download files, or write private outputs.

Most scripts expect private input files under `Dialogue_Summarization/data/`
or `Dialogue_Summarization/analysis/`. Those inputs are not included. Obtain
them only through authorized channels and keep them outside the public Git
history. Scripts that need a chat export accept `CHATGPT_EXPORT_JSON`; the
archive downloader requires the authorized seven Drive file IDs in
`CHATGPT_EXPORT_FILE_IDS` and uses `CHATGPT_EXPORT_WORK_DIR` or a local
Downloads directory. Do not put these values in source or commit them.

For the Ollama recipe, install Ollama and place the authorized
`brahmi-v3.3-q4_k_m.gguf` file beside the Modelfile locally. Model weights are
not part of this repository. Local model/service availability and model
version can affect results.

## Usage

Run a script from the repository root or use its path. Examples:

```powershell
python analyze_dataset.py
python analyze_dataset.py --show-sample
python inspect_benchmark.py
python inspect_benchmark.py --show-content
```

By default, the dataset analyzer and inspection utilities omit raw dialogue,
message rows, summaries, or identifiers where applicable. The explicit
`--show-sample`, `--show-samples`, or `--show-content` switches reveal local
records in the terminal. Conversation extractors additionally require
`--confirm-private-export` before downloading or writing raw content. Treat any
such display or export as private; do not stage or share it without verified
permission.

Experiment scripts retain their own fixed input layouts and parameters. Review
each script and confirm its inputs and output directory before running it.
Scripts may write derived artifacts even when source data is omitted from Git.

## Experiment history

The repository retains successive message-information and pilot analyses
(including V1–V5.5.x), local summarization/translation benchmarks, validation
sampling and audit utilities, and later Stage 154–159 experiment scripts for
classifier diagnostics, cross-validation, context ablations, error analysis,
and blind review. The Stage 67 script is a reproducibility/artifact-release
audit utility. These filenames document the evolution of the work, not a
verified claim that every script was rerun from a clean environment or that
every output is comparable.

No experiment was run in preparing this publication-safety update, and no
results or metrics are asserted here.

## Limitations and data handling

- Raw Hinglish dialogue, validation/conversation identifiers, annotations,
  row-level predictions, model binaries, and confidential experiment outputs
  are not included. No redistribution permission for source dialogue is
  established here.
- AI-assisted labels are provisional. Independent human annotation,
  adjudication, and human-gold evaluation remain pending.
- A Git ignore rule is a safeguard, not a substitute for reviewing the index,
  existing Git history, backups, or any files explicitly force-added.
- Historical scripts may depend on local datasets, specific model checkpoints,
  local services, package versions, and fixed directory layouts. No universal
  dependency lock, data manifest, or clean-room reproduction claim is provided.
- Aggregate agreement on a selected or balanced validation sample would not by
  itself establish population performance or generalization.
- Review data permissions, model/dependency licenses, venue rules, and privacy
  requirements independently before any external release.

## Reproducibility guidance

For a future authorized reproduction, document the Python and package versions,
OS, model/checkpoint revisions, data provenance and permission, immutable input
hashes, script and configuration revisions, random seeds, and output locations.
Keep raw inputs, row-level annotations, identifiers, and context-bearing
predictions in access-controlled storage. Publish only reviewed, permissioned
code and appropriately disclosure-checked aggregates. Do not treat generated
files or previous local reports as independent verification.

## License and citation

No repository-level license or citation metadata is currently supplied. Until
those are reviewed and added, do not infer permission to reuse the code,
research data, model weights, or derived artifacts.
