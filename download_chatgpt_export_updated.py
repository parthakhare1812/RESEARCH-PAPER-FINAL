import argparse
import json
import os
import zipfile
import subprocess
import shutil
import sys
from pathlib import Path
from datetime import datetime

try:
    import gdown
except ImportError:
    raise SystemExit(
        "Missing dependency: gdown\n"
        "Install it with: py -m pip install --upgrade gdown"
    )

try:
    import ijson
except ImportError:
    raise SystemExit(
        "Missing dependency: ijson\n"
        "Install it with: py -m pip install ijson"
    )


# ============================================================
# CONFIGURATION
# ============================================================

FILE_IDS = [
    file_id.strip()
    for file_id in os.environ.get("CHATGPT_EXPORT_FILE_IDS", "").split(",")
    if file_id.strip()
]

# The archive parts will be saved with this common base name.
# 7-Zip will receive:
# chatgpt_export.7z.001, chatgpt_export.7z.002, ... .007
ARCHIVE_BASE_NAME = "chatgpt_export.7z"

TARGET_TITLE = "Dialogue Summarization Plan"

WORK_DIR = Path(
    os.environ.get(
        "CHATGPT_EXPORT_WORK_DIR",
        str(Path.home() / "Downloads" / "dialogue_recovery"),
    )
).expanduser()
PARTS_DIR = WORK_DIR / "parts"
ARCHIVE_DIR = WORK_DIR / "archive"
OUTPUT_DIR = WORK_DIR / "recovered_conversation"

# ============================================================
# FIND 7-ZIP
# ============================================================

def find_7zip():
    executable = shutil.which("7z") or shutil.which("7zz")
    if executable:
        return executable

    candidates = []
    for variable in ("ProgramFiles", "ProgramFiles(x86)"):
        program_files = os.environ.get(variable)
        if program_files:
            candidates.append(Path(program_files) / "7-Zip" / "7z.exe")

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    raise FileNotFoundError(
        "Could not find 7-Zip.\n"
        "Install 7-Zip, or update the 7-Zip path in this script."
    )


SEVEN_ZIP = None


# ============================================================
# DOWNLOAD GOOGLE DRIVE PARTS
# ============================================================

def download_parts():
    print("\nSTEP 1: DOWNLOADING GOOGLE DRIVE FILES")

    if len(FILE_IDS) != 7:
        raise ValueError(
            "Set CHATGPT_EXPORT_FILE_IDS to the seven authorized Google "
            "Drive file IDs, comma-separated. Do not commit the IDs."
        )

    for index, file_id in enumerate(FILE_IDS, start=1):
        filename = f"{ARCHIVE_BASE_NAME}.{index:03d}"
        destination = PARTS_DIR / filename

        # Reuse an existing non-empty part. Delete it manually if
        # you suspect it is an incomplete/failed download.
        if destination.exists() and destination.stat().st_size > 0:
            print(
                f"Part {index}/7 already exists: {filename} "
                f"({destination.stat().st_size / (1024 * 1024):.2f} MB)"
            )
            continue

        if destination.exists():
            destination.unlink()

        print(f"\nDownloading part {index}/7: {filename}")
        url = f"https://drive.google.com/uc?id={file_id}"

        try:
            # Do not pass fuzzy=True: it is not supported by every
            # installed gdown version.
            result = gdown.download(
                url=url,
                output=str(destination),
                quiet=False,
            )
        except Exception as error:
            raise RuntimeError(
                f"Google Drive download failed for part {index}.\n"
                f"Check that the file is shared as 'Anyone with the link - Viewer'.\n"
                f"Original error: {error}"
            ) from error

        if not result or not destination.exists():
            raise RuntimeError(
                f"Download did not produce a file for part {index}.\n"
                "Check the Google Drive sharing permission and try again."
            )

        if destination.stat().st_size == 0:
            destination.unlink(missing_ok=True)
            raise RuntimeError(f"Downloaded part {index} is empty.")

        print(
            f"Downloaded {filename}: "
            f"{destination.stat().st_size / (1024 * 1024):.2f} MB"
        )

    print("\nAll seven part files are present.")


# ============================================================
# VERIFY AND EXTRACT MULTI-VOLUME 7Z ARCHIVE
# ============================================================

def reconstruct_archive():
    print("\nSTEP 2: VERIFYING THE SEVEN ARCHIVE PARTS")

    first_part = PARTS_DIR / f"{ARCHIVE_BASE_NAME}.001"

    for index in range(1, 8):
        part = PARTS_DIR / f"{ARCHIVE_BASE_NAME}.{index:03d}"

        if not part.exists():
            raise FileNotFoundError(f"Missing archive volume: {part}")

        if part.stat().st_size == 0:
            raise RuntimeError(f"Archive volume is empty: {part}")

        print(
            f"Part {index}/7: "
            f"{part.stat().st_size / (1024 * 1024):.2f} MB"
        )

    print("\nSTEP 3: TESTING THE MULTI-VOLUME ARCHIVE")

    test = subprocess.run(
        [SEVEN_ZIP, "t", str(first_part)],
        capture_output=True,
        text=True,
        errors="replace",
    )

    if test.stdout:
        print(test.stdout[-4000:])
    if test.stderr:
        print(test.stderr[-2000:])

    if test.returncode != 0:
        raise RuntimeError(
            "7-Zip archive test failed. One or more volumes may be "
            "missing, incomplete, or not from the same archive."
        )

    print("Archive integrity test passed.")

    print("\nSTEP 4: EXTRACTING THE ORIGINAL CHATGPT EXPORT")

    extraction = subprocess.run(
        [
            SEVEN_ZIP,
            "x",
            str(first_part),
            f"-o{ARCHIVE_DIR}",
            "-y",
        ],
        capture_output=True,
        text=True,
        errors="replace",
    )

    if extraction.stdout:
        print(extraction.stdout[-4000:])
    if extraction.stderr:
        print(extraction.stderr[-2000:])

    if extraction.returncode != 0:
        raise RuntimeError("7-Zip could not extract the multi-volume archive.")

    print(f"Archive extracted to: {ARCHIVE_DIR}")


# ============================================================
# EXTRACT A READABLE MESSAGE FROM CHATGPT CONTENT
# ============================================================

def get_message_text(message):
    content = message.get("content", {})

    if not isinstance(content, dict):
        return ""

    parts = content.get("parts", [])
    extracted = []

    for part in parts:
        if isinstance(part, str):
            extracted.append(part)
        elif isinstance(part, dict):
            text_value = part.get("text")
            if isinstance(text_value, str):
                extracted.append(text_value)

    if extracted:
        return "\n".join(extracted)

    text_value = content.get("text")
    return text_value if isinstance(text_value, str) else ""


def get_active_path_messages(conversation):
    mapping = conversation.get("mapping", {})
    current_node = conversation.get("current_node")

    if not isinstance(mapping, dict):
        return []

    messages = []
    visited = set()
    node_id = current_node

    while node_id and node_id in mapping and node_id not in visited:
        visited.add(node_id)
        node = mapping[node_id]
        message = node.get("message")

        if message:
            messages.append(message)

        node_id = node.get("parent")

    messages.reverse()
    return messages


def format_timestamp(value):
    if value is None:
        return "Unknown time"

    try:
        return datetime.fromtimestamp(value).strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError, OSError, OverflowError):
        return "Unknown time"


# ============================================================
# SEARCH CONVERSATIONS.JSON INSIDE THE ORIGINAL EXPORT ZIP
# ============================================================

def extract_target_conversation():
    print("\nSTEP 5: LOCATING conversations.json")

    zip_files = list(ARCHIVE_DIR.rglob("*.zip"))

    if not zip_files:
        raise FileNotFoundError(
            "No original .zip file was found inside the extracted archive."
        )

    if len(zip_files) > 1:
        print("More than one ZIP file was found:")
        for item in zip_files:
            print(f" - {item}")

        raise RuntimeError(
            "Multiple ZIP files were found. Inspect the list above "
            "and adjust the script to select the correct export."
        )

    original_zip = zip_files[0]
    print(f"Original export: {original_zip}")

    with zipfile.ZipFile(original_zip, "r") as archive:
        candidates = [
            name for name in archive.namelist()
            if Path(name).name.lower() == "conversations.json"
        ]

        if not candidates:
            raise FileNotFoundError(
                "conversations.json was not found inside the ChatGPT export ZIP."
            )

        if len(candidates) > 1:
            print("Multiple conversations.json entries were found:")
            for name in candidates:
                print(f" - {name}")
            raise RuntimeError(
                "Multiple conversations.json entries found; "
                "please inspect the export structure."
            )

        json_member = candidates[0]
        print(f"Reading: {json_member}")
        matches = []

        with archive.open(json_member, "r") as source:
            for count, conversation in enumerate(
                ijson.items(source, "item"), start=1
            ):
                title = conversation.get("title", "")
                if title.strip().casefold() == TARGET_TITLE.casefold():
                    matches.append(conversation)

                if count % 1000 == 0:
                    print(f"Scanned {count:,} conversations...")

    if not matches:
        raise RuntimeError(
            f"No conversation titled '{TARGET_TITLE}' was found."
        )

    if len(matches) > 1:
        print(f"\nFound {len(matches)} conversations with that title:")
        for index, item in enumerate(matches, start=1):
            print(
                f"{index}. ID={item.get('id')} | "
                f"Created={item.get('create_time')} | "
                f"Updated={item.get('update_time')}"
            )
        raise RuntimeError(
            "More than one exact title match was found. "
            "No conversation was selected automatically."
        )

    conversation = matches[0]
    messages = get_active_path_messages(conversation)

    json_output = OUTPUT_DIR / "dialogue_summarization_plan.json"
    txt_output = OUTPUT_DIR / "dialogue_summarization_plan.txt"

    # Save the full original conversation object, including its mapping
    # and metadata, not just the visible transcript.
    with json_output.open("w", encoding="utf-8") as output:
        json.dump(
            conversation,
            output,
            ensure_ascii=False,
            indent=2,
        )

    # Save a readable transcript of the active conversation path.
    with txt_output.open("w", encoding="utf-8") as output:
        output.write(f"TITLE: {conversation.get('title')}\n")
        output.write(f"CONVERSATION ID: {conversation.get('id')}\n")
        output.write(
            f"CREATED: {format_timestamp(conversation.get('create_time'))}\n"
        )
        output.write(
            f"UPDATED: {format_timestamp(conversation.get('update_time'))}\n"
        )
        output.write("=" * 90 + "\n\n")

        for message in messages:
            author = message.get("author", {})
            role = author.get("role", "unknown")

            if role in ("system", "developer"):
                continue

            text_value = get_message_text(message)
            if not text_value.strip():
                continue

            output.write(
                f"[{role.upper()}] "
                f"{format_timestamp(message.get('create_time'))}\n"
            )
            output.write(text_value)
            output.write("\n\n" + "-" * 90 + "\n\n")

    report = {
        "title": conversation.get("title"),
        "conversation_id": conversation.get("id"),
        "created_at": conversation.get("create_time"),
        "updated_at": conversation.get("update_time"),
        "active_path_message_count": len(messages),
        "json_output": str(json_output),
        "transcript_output": str(txt_output),
        "extracted_at": datetime.now().isoformat(),
    }

    report_path = OUTPUT_DIR / "extraction_report.json"
    with report_path.open("w", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)

    print("\nCONVERSATION EXTRACTED SUCCESSFULLY")
    print(f"JSON: {json_output}")
    print(f"TXT:  {txt_output}")
    print(f"Messages on active path: {len(messages)}")


# ============================================================
# MAIN
# ============================================================

def main():
    global SEVEN_ZIP

    parser = argparse.ArgumentParser(
        description="Download and extract an authorized private chat export."
    )
    parser.add_argument(
        "--confirm-private-export",
        action="store_true",
        help="confirm downloading and writing raw conversation data locally",
    )
    args = parser.parse_args()
    if not args.confirm_private_export:
        parser.error(
            "private export download is disabled by default; pass "
            "--confirm-private-export only when intentionally downloading it"
        )

    SEVEN_ZIP = find_7zip()
    for folder in (PARTS_DIR, ARCHIVE_DIR, OUTPUT_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("CHATGPT RESEARCH CONVERSATION RECOVERY")
    print("=" * 65)

    download_parts()
    reconstruct_archive()
    extract_target_conversation()

    print("\n" + "=" * 65)
    print("RECOVERY COMPLETED")
    print("=" * 65)
    print(f"Output folder: {OUTPUT_DIR}")
    print("Keep recovered conversation files private and out of source control.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\nRECOVERY STOPPED")
        print(f"Reason: {error}")
        print("\nFix the reported issue and run the script again.")
        sys.exit(1)
