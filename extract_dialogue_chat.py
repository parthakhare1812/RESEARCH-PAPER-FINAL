
import argparse
import json
import ijson
import os
from pathlib import Path
from datetime import datetime

# ==========================================
# CONFIGURATION
# ==========================================

INPUT_FILE = Path(
    os.environ.get(
        "CHATGPT_EXPORT_JSON",
        str(Path.home() / "Downloads" / "ChatGPT Export" / "conversations.json"),
    )
).expanduser()

OUTPUT_DIR = Path(__file__).resolve().parent / "private_data" / "extracted_conversation"

TARGET_TITLE = "Dialogue Summarization Plan"

OUTPUT_JSON = OUTPUT_DIR / "dialogue_summarization_plan.json"
OUTPUT_TXT = OUTPUT_DIR / "dialogue_summarization_plan.txt"
OUTPUT_INFO = OUTPUT_DIR / "extraction_report.json"


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def extract_message_text(message):
    """
    Extract readable text from different ChatGPT
    message content formats.
    """

    if not isinstance(message, dict):
        return ""

    content = message.get("content", {})

    if not isinstance(content, dict):
        return ""

    parts = content.get("parts", [])

    extracted = []

    for part in parts:
        if isinstance(part, str):
            extracted.append(part)

        elif isinstance(part, dict):
            text = part.get("text")

            if isinstance(text, str):
                extracted.append(text)

    if extracted:
        return "\n".join(extracted)

    text = content.get("text")

    if isinstance(text, str):
        return text

    return ""


def get_timestamp(message):
    """
    Convert message timestamp into readable date.
    """

    timestamp = message.get("create_time")

    if timestamp is None:
        return "Unknown time"

    try:
        return datetime.fromtimestamp(timestamp).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    except (ValueError, TypeError, OSError):
        return "Unknown time"


def extract_conversation_messages(conversation):
    """
    Extract messages from the ChatGPT conversation mapping.
    Preserve the original message order using the
    conversation's current_node and parent relationships.
    """

    mapping = conversation.get("mapping", {})

    if not isinstance(mapping, dict):
        return []

    current_node = conversation.get("current_node")

    ordered_messages = []
    visited = set()

    # Follow the active conversation path backwards.
    node_id = current_node

    while node_id and node_id in mapping and node_id not in visited:
        visited.add(node_id)

        node = mapping[node_id]
        message = node.get("message")

        if message:
            ordered_messages.append(message)

        node_id = node.get("parent")

    # Reverse to get chronological conversation order.
    ordered_messages.reverse()

    # If the active path is unavailable, retain all available messages.
    if not ordered_messages:
        for node in mapping.values():
            message = node.get("message")

            if message:
                ordered_messages.append(message)

    return ordered_messages


# ==========================================
# MAIN EXTRACTION
# ==========================================

def main():
    parser = argparse.ArgumentParser(
        description="Extract a selected conversation into an ignored local folder."
    )
    parser.add_argument(
        "--confirm-private-export",
        action="store_true",
        help="confirm writing raw conversation text and identifiers locally",
    )
    args = parser.parse_args()

    if not args.confirm_private_export:
        parser.error(
            "raw conversation export is disabled by default; pass "
            "--confirm-private-export only when you intend to write private data"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Chat export not found: {INPUT_FILE}. Set CHATGPT_EXPORT_JSON "
            "to its location."
        )

    print("=" * 60)
    print("CHATGPT CONVERSATION EXTRACTION")
    print("=" * 60)

    print(f"\nInput: {INPUT_FILE}")
    print(f"Target: {TARGET_TITLE}")

    matches = []

    print("\nSearching conversations...\n")

    try:
        with INPUT_FILE.open("rb") as file:

            for index, conversation in enumerate(
                ijson.items(file, "item"), start=1
            ):

                title = conversation.get("title", "")

                if title.strip().casefold() == TARGET_TITLE.casefold():
                    matches.append(conversation)

                if index % 500 == 0:
                    print(f"Scanned {index} conversations...")

    except Exception as error:
        print(f"\nExtraction error: {error}")
        return

    print(f"\nTotal matching conversations: {len(matches)}")

    if not matches:
        print("\nConversation not found.")
        print("Check the exact title in your ChatGPT export.")
        return

    if len(matches) > 1:
        print("\nMultiple conversations have this title.")
        for index, conversation in enumerate(matches, start=1):
            print(
                f"{index}. {conversation.get('title')} | "
                f"Created: {conversation.get('create_time')}"
            )

        print("\nAll matching conversations will be saved separately.")

    report_entries = []

    for index, conversation in enumerate(matches, start=1):

        title = conversation.get("title", "Untitled")
        conversation_id = conversation.get("id", "unknown")

        print("\n" + "-" * 60)
        print(f"Extracting: {title}")

        messages = extract_conversation_messages(conversation)

        print(f"Messages recovered: {len(messages)}")

        # Preserve complete original conversation JSON.
        json_path = (
            OUTPUT_JSON
            if len(matches) == 1
            else OUTPUT_DIR / f"dialogue_summarization_plan_{index}.json"
        )

        with json_path.open("w", encoding="utf-8") as output:
            json.dump(
                conversation,
                output,
                ensure_ascii=False,
                indent=2
            )

        # Create a readable chronological transcript.
        txt_path = (
            OUTPUT_TXT
            if len(matches) == 1
            else OUTPUT_DIR / f"dialogue_summarization_plan_{index}.txt"
        )

        with txt_path.open("w", encoding="utf-8") as output:

            output.write(f"TITLE: {title}\n")
            output.write(f"CONVERSATION ID: {conversation_id}\n")
            output.write("=" * 80 + "\n\n")

            for message in messages:

                author = message.get("author", {})
                role = author.get("role", "unknown")

                if role == "system" or role == "developer":
                    continue

                text = extract_message_text(message)

                if not text.strip():
                    continue

                output.write(
                    f"[{role.upper()}] "
                    f"{get_timestamp(message)}\n"
                )

                output.write(text)
                output.write("\n\n" + "-" * 80 + "\n\n")

        entry = {
            "title": title,
            "conversation_id": conversation_id,
            "message_count": len(messages),
            "created_at": conversation.get("create_time"),
            "updated_at": conversation.get("update_time"),
            "json_file": str(json_path.resolve()),
            "transcript_file": str(txt_path.resolve()),
            "json_size_bytes": json_path.stat().st_size,
            "transcript_size_bytes": txt_path.stat().st_size
        }

        report_entries.append(entry)

        print(f"JSON saved: {json_path.resolve()}")
        print(f"TXT saved: {txt_path.resolve()}")

    # Save extraction report.
    report = {
        "target_title": TARGET_TITLE,
        "total_matches": len(matches),
        "extraction_completed": True,
        "extracted_at": datetime.now().isoformat(),
        "conversations": report_entries
    }

    with OUTPUT_INFO.open("w", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("EXTRACTION COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(f"\nOutput folder: {OUTPUT_DIR.resolve()}")

    print("\nGenerated files:")

    for file in OUTPUT_DIR.iterdir():
        if file.is_file():
            print(
                f"- {file.name} "
                f"({file.stat().st_size / 1024:.2f} KB)"
            )

    print("Keep these private exports out of source control and public sharing.")


if __name__ == "__main__":
    raise SystemExit(main())
