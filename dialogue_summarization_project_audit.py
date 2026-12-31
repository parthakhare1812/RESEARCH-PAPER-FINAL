#!/usr/bin/env python3
"""
Read-only Dialogue Summarization project audit packager.

What it does:
- Inventories the project tree and file sizes.
- Records SHA-256 hashes for files up to a configurable size.
- Captures Python/runtime and (if available) Git status/history.
- Copies source code, documentation, manifests, configs and reports into an audit ZIP.
- Records CSV schemas and row counts without copying conversational text datasets.
- Includes small, clearly named metric/result CSVs only when they contain no
  message/context/conversation/summary/rationale text columns.
- Excludes virtual environments, caches, model weights and common raw-data folders.

It DOES NOT modify, rename, delete, move or overwrite anything inside the project.
The audit ZIP and its working folder are created beside the project directory.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

# ---------------------------- Configuration ----------------------------

DEFAULT_ROOT = Path.home() / "Desktop" / "RP-CODE"
MAX_HASH_MB = 100
MAX_INCLUDE_CSV_MB = 10

EXCLUDED_DIR_NAMES = {
    ".venv", "venv", "env", "__pycache__", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", ".ipynb_checkpoints", "node_modules", ".git",
    "site-packages", "dist", "build", "wandb", "mlruns", "checkpoints",
    "models", "model", "weights", "huggingface", ".cache",
}

# These folders commonly contain original or bulk conversational data.
# Their names and file metadata are inventoried, but their contents are not copied.
SENSITIVE_OR_BULK_DIR_HINTS = {
    "raw", "raw_data", "dataset", "datasets", "original_data",
    "source_data", "corpus", "conversations", "downloads",
}

TEXT_COLUMN_HINTS = (
    "message", "text", "conversation", "context", "utterance",
    "summary", "rationale", "content", "dialogue", "transcript",
)

ALWAYS_TEXT_SUFFIXES = {
    ".py", ".md", ".txt", ".json", ".yaml", ".yml", ".toml",
    ".ini", ".cfg", ".ps1", ".bat", ".sh", ".log", ".sql",
    ".xml", ".html", ".rst",
}
DOCUMENT_SUFFIXES = {".docx", ".pdf"}
CONFIG_NAMES = {
    "requirements.txt", "pyproject.toml", "setup.cfg", "setup.py",
    "pipfile", "environment.yml", "conda.yml", ".gitignore",
    "readme", "readme.md", "readme.txt",
}
RESULT_NAME_HINTS = (
    "metric", "result", "comparison", "confusion", "prediction",
    "aggregate", "summary_stats", "performance",
)

# ----------------------------------------------------------------------


def human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{value:.2f} TB"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_excluded_dir(path: Path) -> bool:
    parts = {part.lower() for part in path.parts}
    return any(part in EXCLUDED_DIR_NAMES for part in parts)


def is_bulk_or_sensitive_location(relative: Path) -> bool:
    parts = {part.lower() for part in relative.parts[:-1]}
    return bool(parts & SENSITIVE_OR_BULK_DIR_HINTS)


def csv_metadata(path: Path) -> dict:
    result = {
        "file": str(path),
        "readable": False,
        "columns": [],
        "row_count": None,
        "contains_text_like_columns": None,
        "error": None,
    }
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            headers = next(reader, [])
            result["columns"] = headers
            lowered = [h.strip().lower() for h in headers]
            result["contains_text_like_columns"] = any(
                hint in column for column in lowered for hint in TEXT_COLUMN_HINTS
            )
            count = 0
            for _ in reader:
                count += 1
            result["row_count"] = count
            result["readable"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def run_git(root: Path, args: list[str]) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        output = completed.stdout.strip()
        error = completed.stderr.strip()
        return output if output else (error or f"(exit code {completed.returncode})")
    except Exception as exc:
        return f"Git information unavailable: {exc}"


def main() -> None:
    print("\n=== Dialogue Summarization: Read-only Project Audit ===\n")
    entered = input(f"Project folder [{DEFAULT_ROOT}]: ").strip().strip('"')
    root = Path(entered).expanduser() if entered else DEFAULT_ROOT
    root = root.resolve()

    if not root.exists() or not root.is_dir():
        print(f"\nERROR: Project folder does not exist: {root}")
        print("Enter the folder that contains Dialogue_Summarization and its scripts.")
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = root.parent / f"{root.name}_AUDIT_{timestamp}"
    package_dir = output_dir / "review_bundle"
    package_dir.mkdir(parents=True, exist_ok=False)

    inventory = []
    csv_reports = []
    copied = []
    skipped = []
    total_bytes = 0

    print(f"Scanning: {root}")
    print("This may take a few minutes for a large project. Original files are read-only.\n")

    for current, dirs, files in os.walk(root):
        current_path = Path(current)
        dirs[:] = sorted(
            d for d in dirs
            if d.lower() not in EXCLUDED_DIR_NAMES
            and not (current_path / d).is_symlink()
        )

        for filename in sorted(files):
            source = current_path / filename
            if source.is_symlink() or not source.is_file():
                continue

            relative = source.relative_to(root)
            size = source.stat().st_size
            total_bytes += size
            suffix = source.suffix.lower()
            entry = {
                "path": relative.as_posix(),
                "size_bytes": size,
                "size_human": human_size(size),
                "extension": suffix,
                "sha256": None,
                "hash_status": "not_calculated",
                "included_in_bundle": False,
                "handling": "",
            }

            # Hash modest files. Avoid spending a long time hashing huge datasets.
            if size <= MAX_HASH_MB * 1024 * 1024:
                try:
                    entry["sha256"] = sha256_file(source)
                    entry["hash_status"] = "calculated"
                except Exception as exc:
                    entry["hash_status"] = f"error: {exc}"
            else:
                entry["hash_status"] = f"skipped_over_{MAX_HASH_MB}MB"

            if suffix == ".csv":
                meta = csv_metadata(source)
                meta["relative_path"] = relative.as_posix()
                meta["size_bytes"] = size
                csv_reports.append(meta)

            include = False
            handling = "metadata_only"

            if is_bulk_or_sensitive_location(relative):
                handling = "excluded_bulk_or_sensitive_folder"
            elif suffix in ALWAYS_TEXT_SUFFIXES or source.name.lower() in CONFIG_NAMES:
                include = True
                handling = "copied_source_or_documentation"
            elif suffix in DOCUMENT_SUFFIXES:
                include = True
                handling = "copied_research_document"
            elif suffix == ".csv":
                meta = csv_reports[-1]
                name_lower = source.name.lower()
                is_named_result = any(hint in name_lower for hint in RESULT_NAME_HINTS)
                safe_schema = meta.get("readable") and not meta.get(
                    "contains_text_like_columns", True
                )
                small_enough = size <= MAX_INCLUDE_CSV_MB * 1024 * 1024
                if is_named_result and safe_schema and small_enough:
                    include = True
                    handling = "copied_small_result_csv_no_text_like_columns"
                else:
                    handling = "schema_and_row_count_only_no_csv_content"
            elif suffix in {".xlsx", ".xls", ".parquet", ".pkl", ".pickle", ".feather"}:
                handling = "metadata_only_binary_or_tabular_file"
            elif suffix in {".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".h5", ".hdf5"}:
                handling = "excluded_model_or_weight_file"
            elif suffix in {".zip", ".7z", ".rar", ".tar", ".gz"}:
                handling = "metadata_only_archive_not_nested"

            if include:
                destination = package_dir / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.copy2(source, destination)
                    entry["included_in_bundle"] = True
                    copied.append(relative.as_posix())
                except Exception as exc:
                    handling = f"copy_error: {exc}"
                    skipped.append(relative.as_posix())

            entry["handling"] = handling
            inventory.append(entry)

    # Save inventory and CSV metadata.
    (package_dir / "file_inventory.json").write_text(
        json.dumps(inventory, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (package_dir / "csv_schema_and_row_counts.json").write_text(
        json.dumps(csv_reports, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Environment and repository state.
    environment = {
        "audit_created_local": datetime.now().astimezone().isoformat(),
        "project_root": str(root),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "project_total_size_bytes": total_bytes,
        "project_total_size_human": human_size(total_bytes),
        "files_in_inventory": len(inventory),
        "files_copied": len(copied),
        "files_skipped_on_copy_error": skipped,
        "git": {
            "is_repository": (root / ".git").exists(),
            "status_porcelain": run_git(root, ["status", "--short"]),
            "recent_commits": run_git(root, ["log", "-5", "--oneline", "--decorate"]),
            "current_branch": run_git(root, ["branch", "--show-current"]),
        },
    }
    (package_dir / "environment_and_git.json").write_text(
        json.dumps(environment, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Human-readable project tree and audit notes.
    tree_lines = [f"PROJECT ROOT: {root}", ""]
    for item in inventory:
        tree_lines.append(
            f"{item['path']}  |  {item['size_human']}  |  {item['handling']}"
        )
    (package_dir / "project_file_listing.txt").write_text(
        "\n".join(tree_lines), encoding="utf-8"
    )

    readme = f"""# Dialogue Summarization — Project Audit Bundle

Created: {environment['audit_created_local']}
Source project: {root}
Total inventoried files: {len(inventory)}
Total source size: {human_size(total_bytes)}
Files copied into this bundle: {len(copied)}

## Safety and scope
- The source project was only read; no source files were modified.
- `.venv`, Git internals, caches, model weights and common bulk-data folders were excluded.
- CSV files are inventoried with headers and row counts.
- Only small CSVs with result-like filenames and no text-like columns were copied.
- Conversation/message/context/summary/rationale-bearing CSV contents were not copied.
- Large files have metadata recorded; SHA-256 is skipped above {MAX_HASH_MB} MB.
- Review `file_inventory.json` and `csv_schema_and_row_counts.json` for the complete inventory.

## Important
This bundle is a project-state inspection package, not a complete backup and not a runnable copy
of the project. Original datasets and binary/model files remain in their original locations.
"""
    (package_dir / "README_AUDIT.txt").write_text(readme, encoding="utf-8")

    zip_path = output_dir / f"{root.name}_project_audit.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file_path in package_dir.rglob("*"):
            if file_path.is_file():
                archive.write(file_path, file_path.relative_to(package_dir))

    print("\n=== AUDIT COMPLETE ===")
    print(f"Project files inventoried : {len(inventory)}")
    print(f"Total source size         : {human_size(total_bytes)}")
    print(f"Files copied for review   : {len(copied)}")
    print(f"CSV files schema-audited  : {len(csv_reports)}")
    print(f"\nAudit ZIP:\n{zip_path}")
    print(f"\nAudit folder:\n{output_dir}")
    print("\nUpload ONLY the generated ZIP here. Do not upload the original 1 GB folder.")
    print("Keep the original project folder unchanged.")


if __name__ == "__main__":
    main()
