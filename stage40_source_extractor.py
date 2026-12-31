
import os
import json
import hashlib
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "stage40_source_extraction.txt"

EXCLUDED_DIRS = {
    ".git", ".venv", "venv", "__pycache__",
    "node_modules", "architecture_audit",
    ".idea", ".pytest_cache"
}

SOURCE_EXTENSIONS = {
    ".py", ".md", ".json", ".yaml", ".yml",
    ".toml", ".ini", ".cfg"
}

IMPORTANT_TERMS = [
    "validation_sample",
    "v5_5_8_9",
    "v5_5_8_8",
    "v5_5_8_7",
    "regression_suite",
    "annotation_progress",
    "blind_annotation_guide",
    "sampling",
    "annotation",
    "classifier"
]

MAX_FILE_SIZE = 2 * 1024 * 1024


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_relevant(path):
    name = path.name.lower()
    return any(term in name for term in IMPORTANT_TERMS)


def extract():
    records = []
    selected = []

    for current, dirs, filenames in os.walk(ROOT):
        dirs[:] = sorted(
            d for d in dirs
            if d not in EXCLUDED_DIRS
        )

        for filename in sorted(filenames):
            path = Path(current) / filename

            if path == OUTPUT:
                continue

            if path.suffix.lower() not in SOURCE_EXTENSIONS:
                continue

            try:
                size = path.stat().st_size
                relative = str(path.relative_to(ROOT))

                records.append({
                    "path": relative,
                    "size_bytes": size,
                    "sha256": sha256(path)
                })

                if is_relevant(path):
                    selected.append(path)

            except OSError as e:
                print(f"Skipped {path}: {e}")

    # Include likely project entry points and dependency files.
    for record in records:
        name = Path(record["path"]).name.lower()
        if name in {
            "requirements.txt",
            "pyproject.toml",
            "setup.py",
            "setup.cfg",
            "environment.yml",
            "config.py",
            "settings.py",
            "main.py"
        }:
            selected.append(ROOT / record["path"])

    selected = sorted(set(selected))

    with OUTPUT.open("w", encoding="utf-8") as out:
        out.write("STAGE 40 - SOURCE CODE EXTRACTION\n")
        out.write("=" * 90 + "\n")
        out.write(f"Project root: {ROOT}\n")
        out.write(f"Extraction date: {datetime.now().isoformat()}\n")
        out.write(f"Source files indexed: {len(records)}\n")
        out.write(f"Selected files: {len(selected)}\n\n")

        out.write("PROJECT SOURCE INVENTORY\n")
        out.write("=" * 90 + "\n")

        for record in records:
            out.write(
                f"\n{record['path']}\n"
                f"Size: {record['size_bytes']} bytes\n"
                f"SHA256: {record['sha256']}\n"
            )

        out.write("\n\nSELECTED SOURCE FILE CONTENTS\n")
        out.write("=" * 90 + "\n")

        for path in selected:
            relative = path.relative_to(ROOT)

            out.write("\n\n" + "#" * 90 + "\n")
            out.write(f"FILE: {relative}\n")
            out.write("#" * 90 + "\n")

            try:
                if path.stat().st_size > MAX_FILE_SIZE:
                    out.write("[SKIPPED: FILE EXCEEDS 2 MB]\n")
                    continue

                content = path.read_text(
                    encoding="utf-8-sig",
                    errors="replace"
                )

                out.write(content)

            except Exception as e:
                out.write(f"[READ ERROR: {e}]\n")

    print("\nSTAGE 40 EXTRACTION COMPLETED")
    print(f"Project: {ROOT}")
    print(f"Files indexed: {len(records)}")
    print(f"Files extracted: {len(selected)}")
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    extract()
