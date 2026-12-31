
import os
import json
import csv
import hashlib
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent

OUTPUT_DIR = ROOT / "architecture_audit"
OUTPUT_DIR.mkdir(exist_ok=True)

EXCLUDED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    ".idea",
    ".pytest_cache"
}

IMPORTANT_EXTENSIONS = {
    ".py", ".ipynb", ".csv", ".json", ".md",
    ".txt", ".yaml", ".yml", ".toml", ".ini",
    ".cfg", ".log", ".xlsx", ".parquet",
    ".pkl", ".joblib", ".sql"
}

KEYWORDS = [
    "v5_5_7",
    "v5_5_8",
    "stage23",
    "stage24",
    "stage25",
    "sampling",
    "sample_manifest",
    "annotation",
    "contextual_review",
    "candidate",
    "proposal",
    "classifier",
    "validation",
    "evaluation",
    "prompt"
]

files = []
directories = []
extension_counts = {}
keyword_matches = []
hash_map = {}

def sha256_file(path):
    digest = hashlib.sha256()

    try:
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except Exception:
        return None


def scan_project():
    for current_root, dirnames, filenames in os.walk(ROOT):

        dirnames[:] = sorted(
            d for d in dirnames
            if d not in EXCLUDED_DIRS
            and d != OUTPUT_DIR.name
        )

        current_path = Path(current_root)

        if current_path != ROOT:
            directories.append(str(current_path.relative_to(ROOT)))

        for filename in sorted(filenames):
            path = current_path / filename

            try:
                stat = path.stat()
                relative_path = str(path.relative_to(ROOT))
                extension = path.suffix.lower()

                record = {
                    "path": relative_path,
                    "name": filename,
                    "extension": extension,
                    "size_bytes": stat.st_size,
                    "modified": datetime.fromtimestamp(
                        stat.st_mtime
                    ).isoformat(timespec="seconds")
                }

                if extension in IMPORTANT_EXTENSIONS:
                    files.append(record)
                    extension_counts[extension] = (
                        extension_counts.get(extension, 0) + 1
                    )

                name_lower = filename.lower()

                matched = [
                    keyword for keyword in KEYWORDS
                    if keyword in name_lower
                ]

                if matched:
                    keyword_matches.append({
                        "path": relative_path,
                        "matched_keywords": matched
                    })

                if stat.st_size <= 100 * 1024 * 1024:
                    file_hash = sha256_file(path)

                    if file_hash:
                        hash_map.setdefault(file_hash, []).append(
                            relative_path
                        )

            except (PermissionError, OSError) as error:
                print(f"Skipped: {path} | {error}")


def build_tree():
    lines = [ROOT.name + "/"]

    for current_root, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in EXCLUDED_DIRS
            and d != OUTPUT_DIR.name
        )

        current_path = Path(current_root)
        depth = len(current_path.relative_to(ROOT).parts)

        for dirname in sorted(dirnames):
            lines.append(
                "    " * depth + "├── " + dirname + "/"
            )

        for filename in sorted(filenames):
            path = current_path / filename

            if path.suffix.lower() in IMPORTANT_EXTENSIONS:
                lines.append(
                    "    " * depth + "├── " + filename
                )

    return "\n".join(lines)


def save_reports():
    duplicate_groups = [
        paths for paths in hash_map.values()
        if len(paths) > 1
    ]

    report = {
        "project_root": str(ROOT),
        "audit_date": datetime.now().isoformat(),
        "total_directories": len(directories),
        "total_tracked_files": len(files),
        "extension_counts": extension_counts,
        "keyword_matches": keyword_matches,
        "duplicate_file_groups": duplicate_groups,
        "files": files
    }

    json_path = OUTPUT_DIR / "project_inventory.json"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    csv_path = OUTPUT_DIR / "project_inventory.csv"

    with csv_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        if files:
            writer = csv.DictWriter(
                f,
                fieldnames=files[0].keys()
            )
            writer.writeheader()
            writer.writerows(files)

    tree_path = OUTPUT_DIR / "project_structure.txt"

    with tree_path.open("w", encoding="utf-8") as f:
        f.write(build_tree())

    summary_path = OUTPUT_DIR / "audit_summary.txt"

    with summary_path.open("w", encoding="utf-8") as f:
        f.write("PROJECT ARCHITECTURE AUDIT\n")
        f.write("=" * 50 + "\n")
        f.write(f"Project root: {ROOT}\n")
        f.write(f"Directories: {len(directories)}\n")
        f.write(f"Tracked files: {len(files)}\n\n")

        f.write("FILE TYPES\n")
        for ext, count in sorted(extension_counts.items()):
            f.write(f"{ext}: {count}\n")

        f.write("\nIMPORTANT FILENAME MATCHES\n")
        for item in keyword_matches:
            f.write(
                f"{item['path']} -> "
                f"{', '.join(item['matched_keywords'])}\n"
            )

        f.write("\nDUPLICATE FILE GROUPS\n")
        for group in duplicate_groups:
            f.write("\n".join(group) + "\n\n")


def main():
    print("Starting read-only project audit...")
    print(f"Project root: {ROOT}")

    scan_project()
    save_reports()

    print("\nAUDIT COMPLETED")
    print(f"Directories: {len(directories)}")
    print(f"Tracked files: {len(files)}")
    print(f"Output folder: {OUTPUT_DIR}")

    print("\nGenerated reports:")
    print("- project_inventory.json")
    print("- project_inventory.csv")
    print("- project_structure.txt")
    print("- audit_summary.txt")


if __name__ == "__main__":
    main()
