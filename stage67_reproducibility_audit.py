#!/usr/bin/env python
"""
Stage 67 — Final Reproducibility and Artifact-Release Audit
Read-only with respect to all existing project files.

Creates a new, timestamped output folder under:
  RP-CODE/Dialogue_Summarization/analysis/stage67_reproduction_<timestamp>/

It does NOT overwrite Stage 25, Stage 57, Stage 60, Stage 66, classifier,
dataset, or other historical files.

Requirements:
  - Run from the project's existing .venv.
  - pandas must be installed (the project already uses pandas).
  - python-docx is optional; Markdown/CSV/JSON outputs are always produced.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import importlib.util
import json
import re
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_DEFAULT = Path(__file__).resolve().parent
ALLOWED_FUNCTIONS = {
    "Proposal",
    "Acceptance",
    "Commitment",
    "Conversational Transition",
    "Other",
}

BASE_COLUMNS = [
    "validation_id",
    "conversation_id",
    "sampling_stratum_v5_4",
    "stage24_reviewed_function",
    "stage24_reviewed_binary",
    "stage24_reviewed_ambiguity",
    "proposal_function_v5_5_7",
    "proposal_indicator_v5_5_7",
    "proposal_ambiguous_v5_5_7",
    "proposal_function_v5_5_8_7",
    "proposal_indicator_v5_5_8_7",
    "proposal_ambiguous_v5_5_8_7",
    "proposal_function_v5_5_8_8",
    "proposal_indicator_v5_5_8_8",
    "proposal_ambiguous_v5_5_8_8",
    "proposal_function_v5_5_8_9",
    "proposal_indicator_v5_5_8_9",
    "proposal_ambiguous_v5_5_8_9",
]

CONTEXT_COLUMNS = [
    "validation_id",
    "conversation_id",
    "message_position",
    "speaker",
    "message",
    "previous_message",
    "next_message",
]

RERUN_COLUMNS = [
    "proposal_function_v5_5_8_9_rerun",
    "proposal_indicator_v5_5_8_9_rerun",
    "proposal_decision_reason_v5_5_8_9_rerun",
    "proposal_ambiguous_v5_5_8_9_rerun",
]

ANNOTATION_FIELDS = [
    "function_label",
    "binary_proposal_label",
    "ambiguous",
    "confidence",
    "rationale",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> pd.DataFrame:
    # utf-8-sig handles the BOM used by some of the project's CSV outputs.
    try:
        return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=True)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="utf-8", keep_default_na=True)


def truthy(value: Any) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def binary(value: Any) -> int:
    if pd.isna(value):
        raise ValueError("Encountered a missing binary label.")
    try:
        n = int(float(value))
    except Exception as exc:
        raise ValueError(f"Invalid binary label: {value!r}") from exc
    if n not in (0, 1):
        raise ValueError(f"Binary label must be 0 or 1, got {value!r}")
    return n


def canonical(value: Any) -> str:
    if pd.isna(value):
        return "<NA>"
    if isinstance(value, bool):
        return "true" if value else "false"
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    s = str(value).strip()
    if s.lower() in {"true", "false"}:
        return s.lower()
    return s


def compare_frames(left: pd.DataFrame, right: pd.DataFrame) -> dict[str, Any]:
    common = [c for c in left.columns if c in right.columns]
    missing_left = [c for c in right.columns if c not in left.columns]
    missing_right = [c for c in left.columns if c not in right.columns]

    row_count_equal = len(left) == len(right)
    changed_cells = 0
    changed_by_column: dict[str, int] = {}

    if row_count_equal:
        for col in common:
            a = left[col].reset_index(drop=True).map(canonical)
            b = right[col].reset_index(drop=True).map(canonical)
            n = int((a != b).sum())
            changed_by_column[col] = n
            changed_cells += n
    else:
        changed_cells = -1

    return {
        "left_rows": len(left),
        "right_rows": len(right),
        "left_columns": len(left.columns),
        "right_columns": len(right.columns),
        "common_columns": common,
        "missing_from_left": missing_left,
        "missing_from_right": missing_right,
        "row_count_equal": row_count_equal,
        "changed_cells_in_common_columns": changed_cells,
        "changed_by_column": changed_by_column,
        "exact_match_on_common_columns": row_count_equal and changed_cells == 0,
        "exact_schema_match": list(left.columns) == list(right.columns),
    }


def metrics_for(y_true: list[int], y_pred: list[int], f_true: list[str], f_pred: list[str]) -> dict[str, Any]:
    tn = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)
    n = len(y_true)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": n,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "accuracy": (tn + tp) / n if n else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "five_class_agreement": (
            sum(1 for a, b in zip(f_true, f_pred) if a == b) / n if n else 0.0
        ),
    }


def write_docx_if_available(markdown_text: str, path: Path, title: str) -> bool:
    try:
        from docx import Document
        from docx.shared import Inches, Pt
    except Exception:
        return False

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)

    styles = doc.styles
    styles["Normal"].font.name = "Calibri"
    styles["Normal"].font.size = Pt(9)

    lines = markdown_text.splitlines()
    in_table = False
    table_rows: list[list[str]] = []

    def flush_table():
        nonlocal table_rows
        if not table_rows:
            return
        rows = [r for r in table_rows if not all(re.fullmatch(r":?-{3,}:?", c.strip()) for c in r)]
        if rows:
            cols = max(len(r) for r in rows)
            table = doc.add_table(rows=0, cols=cols)
            table.style = "Light Shading Accent 1"
            for ri, row in enumerate(rows):
                cells = table.add_row().cells
                for ci in range(cols):
                    cells[ci].text = row[ci].strip() if ci < len(row) else ""
        table_rows = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            in_table = True
            table_rows.append([c.strip() for c in stripped.strip("|").split("|")])
            continue
        if in_table:
            flush_table()
            in_table = False

        if not stripped:
            continue
        if stripped.startswith("# "):
            doc.add_heading(stripped[2:].strip(), level=0)
        elif stripped.startswith("## "):
            doc.add_heading(stripped[3:].strip(), level=1)
        elif stripped.startswith("### "):
            doc.add_heading(stripped[4:].strip(), level=2)
        elif stripped.startswith("- "):
            doc.add_paragraph(stripped[2:].strip(), style="List Bullet")
        elif re.match(r"^\d+\.\s+", stripped):
            doc.add_paragraph(re.sub(r"^\d+\.\s+", "", stripped), style="List Number")
        else:
            # Remove simple Markdown emphasis markers while retaining wording.
            clean = stripped.replace("**", "").replace("`", "").replace("*", "")
            doc.add_paragraph(clean)

    if in_table:
        flush_table()

    if title:
        doc.core_properties.title = title
    doc.save(path)
    return True


def main() -> int:
    print("\n=== Stage 67: Reproducibility and Artifact-Release Audit ===")
    print("This audit reads frozen inputs and writes only to a new timestamped folder.")
    root_input = input(f"Project folder [{PROJECT_DEFAULT}]: ").strip()
    root = Path(root_input).expanduser().resolve() if root_input else PROJECT_DEFAULT

    analysis = root / "Dialogue_Summarization" / "analysis"
    if not root.exists() or not analysis.exists():
        print(f"ERROR: Project or analysis folder not found: {analysis}")
        return 2

    files = {
        "classifier": analysis / "run_v5_5_8_9_classifier.py",
        "diagnostic_runner": analysis / "run_stage57_v5589_diagnostic.py",
        "stage25_comparison": analysis / "stage25_all_300_version_comparison.csv",
        "context": analysis / "v5_5_8_7_fresh_validation_ai_reference_classifier_comparison_300.csv",
        "stage57_archived_output": analysis / "stage57_v5_5_8_9_diagnostic_predictions_300.csv",
        "stage57_report": analysis / "stage57_diagnostic_execution_report.md",
        "stage57_manifest": analysis / "stage57_manifest.json",
        "annotator_a": analysis / "stage60_annotator_A_blind_sheet.csv",
        "annotator_b": analysis / "stage60_annotator_B_blind_sheet.csv",
        "stage66_manifest": analysis / "stage66_manifest.json",
        "stage66_report": analysis / "stage66_human_validation_evidence_closure_report.md",
        "stage66_paper": analysis / "stage66_human_validation_updated_research_paper.md",
        "stage64_license_report": analysis / "stage64_dataset_license_audit_report.md",
        "stage65_permission_email": analysis / "stage65_dataset_owner_permission_email.txt",
    }

    missing = [f"{key}: {path}" for key, path in files.items() if not path.is_file()]
    if missing:
        print("\nERROR: Required Stage 67 inputs are missing. No audit outputs were created.")
        for item in missing:
            print(" -", item)
        print("\nPlease do not substitute similarly named files. Send this missing-file list.")
        return 3

    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    output_dir = analysis / f"stage67_reproduction_{timestamp}"
    output_dir.mkdir(parents=False, exist_ok=False)

    try:
        # Source parsing and fingerprints.
        source_parse = {}
        for key in ("classifier", "diagnostic_runner"):
            source = files[key].read_text(encoding="utf-8")
            ast.parse(source, filename=str(files[key]))
            source_parse[key] = "PASS"

        hashes = {
            key: {"path_relative_to_project": str(path.relative_to(root)),
                  "size_bytes": path.stat().st_size,
                  "sha256": sha256_file(path)}
            for key, path in files.items()
        }

        # Load and validate source tables.
        base = read_csv(files["stage25_comparison"])
        context = read_csv(files["context"])
        archived = read_csv(files["stage57_archived_output"])

        for col in BASE_COLUMNS:
            if col not in base.columns:
                raise ValueError(f"Stage 25 comparison missing required column: {col}")
        for col in CONTEXT_COLUMNS:
            if col not in context.columns:
                raise ValueError(f"Context file missing required column: {col}")

        if len(base) != 300 or base["validation_id"].nunique() != 300:
            raise ValueError("Stage 25 comparison is not exactly 300 unique validation IDs.")
        if base["conversation_id"].nunique() != 300:
            raise ValueError("Stage 25 comparison does not contain 300 unique conversations.")
        if len(context) != 300 or context["validation_id"].nunique() != 300:
            raise ValueError("Context file is not exactly 300 unique validation IDs.")
        if context["conversation_id"].nunique() != 300:
            raise ValueError("Context file does not contain 300 unique conversations.")

        joined = base.merge(
            context[CONTEXT_COLUMNS],
            on=["validation_id", "conversation_id"],
            how="left",
            validate="one_to_one",
            indicator=True,
            sort=False,
        )
        matched_rows = int((joined["_merge"] == "both").sum())
        unmatched_rows = int((joined["_merge"] != "both").sum())
        if len(joined) != 300 or matched_rows != 300 or unmatched_rows != 0:
            raise ValueError(
                f"Stage25/context alignment failed: rows={len(joined)}, "
                f"matched={matched_rows}, unmatched={unmatched_rows}"
            )
        joined = joined.drop(columns=["_merge"])

        if len(archived) != 300 or archived["validation_id"].nunique() != 300:
            raise ValueError("Archived Stage 57 output is not exactly 300 unique validation IDs.")
        if archived["conversation_id"].nunique() != 300:
            raise ValueError("Archived Stage 57 output does not contain 300 unique conversations.")

        # Check identity alignment across the archived output and reconstructed inputs.
        identity_cols = ["validation_id", "conversation_id"]
        archive_identity = archived[identity_cols].reset_index(drop=True).astype(str)
        joined_identity = joined[identity_cols].reset_index(drop=True).astype(str)
        identity_order_equal = archive_identity.equals(joined_identity)
        if not identity_order_equal:
            # Order may differ, but the one-to-one ID pair set must still match.
            a = set(map(tuple, archive_identity.to_numpy().tolist()))
            b = set(map(tuple, joined_identity.to_numpy().tolist()))
            if a != b:
                raise ValueError("Archived Stage 57 identity pairs do not match Stage 25/context pairs.")

        # Execute the classifier directly; do not call runner.main() because that runner
        # writes to its historical Stage 57 output path.
        spec = importlib.util.spec_from_file_location("stage67_v5589_classifier", files["classifier"])
        if spec is None or spec.loader is None:
            raise RuntimeError("Could not load V5.5.8.9 classifier module.")
        clf = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(clf)

        predictions = []
        for _, row in joined.iterrows():
            item = {
                "message": row["message"],
                "previous_message": "" if pd.isna(row["previous_message"]) else row["previous_message"],
                "next_message": "" if pd.isna(row["next_message"]) else row["next_message"],
                "proposal_function_v5_5_7": row["proposal_function_v5_5_7"],
                "proposal_indicator_v5_5_7": binary(row["proposal_indicator_v5_5_7"]),
                "proposal_ambiguous_v5_5_7": truthy(row["proposal_ambiguous_v5_5_7"]),
            }
            predictions.append(clf.classify_v5_5_8_9(item))

        pred = pd.DataFrame(predictions, columns=RERUN_COLUMNS)
        result = pd.concat(
            [
                joined[
                    [
                        "validation_id", "conversation_id", "message_position", "speaker",
                        "sampling_stratum_v5_4", "message", "previous_message", "next_message",
                        "proposal_function_v5_5_7", "proposal_indicator_v5_5_7",
                        "proposal_function_v5_5_8_7", "proposal_indicator_v5_5_8_7",
                        "proposal_function_v5_5_8_8", "proposal_indicator_v5_5_8_8",
                        "proposal_function_v5_5_8_9", "proposal_indicator_v5_5_8_9",
                        "proposal_ambiguous_v5_5_8_9",
                    ]
                ].reset_index(drop=True),
                pred.reset_index(drop=True),
            ],
            axis=1,
        )

        result["matches_recorded_v5_5_8_9"] = result.apply(
            lambda r: (
                canonical(r["proposal_function_v5_5_8_9"])
                == canonical(r["proposal_function_v5_5_8_9_rerun"])
                and binary(r["proposal_indicator_v5_5_8_9"])
                == binary(r["proposal_indicator_v5_5_8_9_rerun"])
                and truthy(r["proposal_ambiguous_v5_5_8_9"])
                == truthy(r["proposal_ambiguous_v5_5_8_9_rerun"])
            ),
            axis=1,
        )
        result["changed_from_v5_5_8_8"] = result.apply(
            lambda r: (
                canonical(r["proposal_function_v5_5_8_8"])
                != canonical(r["proposal_function_v5_5_8_9_rerun"])
                or binary(r["proposal_indicator_v5_5_8_8"])
                != binary(r["proposal_indicator_v5_5_8_9_rerun"])
            ),
            axis=1,
        )
        result["binary_contract_valid"] = result.apply(
            lambda r: binary(r["proposal_indicator_v5_5_8_9_rerun"])
            == int(canonical(r["proposal_function_v5_5_8_9_rerun"]) == "Proposal"),
            axis=1,
        )
        result["function_allowed"] = result[
            "proposal_function_v5_5_8_9_rerun"
        ].isin(ALLOWED_FUNCTIONS)

        wrapper_matches = int(result["matches_recorded_v5_5_8_9"].sum())
        contract_valid = bool(result["binary_contract_valid"].all())
        labels_valid = bool(result["function_allowed"].all())

        # Compare the new output to the archived Stage 57 file across every shared column.
        comparison = compare_frames(result, archived)
        comparison["wrapper_matches_recorded_v5589"] = wrapper_matches
        comparison["binary_contract_valid_all"] = contract_valid
        comparison["allowed_function_labels_valid_all"] = labels_valid
        comparison["identity_order_equal"] = identity_order_equal

        # Recompute all four aggregate metrics from the Stage 25 row-level records.
        ref_binary = [binary(v) for v in base["stage24_reviewed_binary"].tolist()]
        ref_function = [str(v).strip() for v in base["stage24_reviewed_function"].tolist()]
        metric_rows = []
        versions = [
            ("v5_5_7", "proposal_indicator_v5_5_7", "proposal_function_v5_5_7"),
            ("v5_5_8_7", "proposal_indicator_v5_5_8_7", "proposal_function_v5_5_8_7"),
            ("v5_5_8_8", "proposal_indicator_v5_5_8_8", "proposal_function_v5_5_8_8"),
            ("v5_5_8_9", "proposal_indicator_v5_5_8_9", "proposal_function_v5_5_8_9"),
        ]
        for version, binary_col, function_col in versions:
            pred_binary = [binary(v) for v in base[binary_col].tolist()]
            pred_function = [str(v).strip() for v in base[function_col].tolist()]
            overall = metrics_for(ref_binary, pred_binary, ref_function, pred_function)
            metric_rows.append({"version": version, "stratum": "ALL", **overall})
            for stratum in sorted(base["sampling_stratum_v5_4"].dropna().unique(), key=str):
                mask = base["sampling_stratum_v5_4"].astype(str) == str(stratum)
                idx = [i for i, flag in enumerate(mask.tolist()) if flag]
                sub = metrics_for(
                    [ref_binary[i] for i in idx],
                    [pred_binary[i] for i in idx],
                    [ref_function[i] for i in idx],
                    [pred_function[i] for i in idx],
                )
                metric_rows.append({"version": version, "stratum": str(stratum), **sub})
        metrics_df = pd.DataFrame(metric_rows)

        # Audit Stage 60 independent annotation templates.
        annotation_rows = []
        annotation_id_sets = {}
        for label in ("A", "B"):
            path = files["annotator_a"] if label == "A" else files["annotator_b"]
            sheet = read_csv(path)
            required = ["item_id", *ANNOTATION_FIELDS]
            missing_cols = [c for c in required if c not in sheet.columns]
            if missing_cols:
                raise ValueError(f"Annotator {label} sheet missing columns: {missing_cols}")
            annotation_id_sets[label] = set(sheet["item_id"].dropna().astype(str))
            nonempty = {
                field: int(sheet[field].fillna("").astype(str).str.strip().ne("").sum())
                for field in ANNOTATION_FIELDS
            }
            annotation_rows.append({
                "annotator": label,
                "rows": len(sheet),
                "unique_item_ids": int(sheet["item_id"].nunique()),
                "completed_function_labels": nonempty["function_label"],
                "completed_binary_labels": nonempty["binary_proposal_label"],
                "completed_ambiguity_flags": nonempty["ambiguous"],
                "completed_confidence_values": nonempty["confidence"],
                "completed_rationales": nonempty["rationale"],
                "all_annotation_fields_blank": all(v == 0 for v in nonempty.values()),
                "missing_required_columns": ";".join(missing_cols),
            })
        annotation_same_ids = annotation_id_sets["A"] == annotation_id_sets["B"]

        # Limited source-code hygiene scan. This is not a security or legal review.
        source_text = files["classifier"].read_text(encoding="utf-8") + "\n" + files["diagnostic_runner"].read_text(encoding="utf-8")
        hygiene = {
            "http_urls_found": len(re.findall(r"https?://", source_text, flags=re.I)),
            "possible_secret_assignment_patterns": len(re.findall(
                r"(?i)(api[_-]?key|secret|password|token)\s*=\s*['\"][^'\"]{8,}['\"]",
                source_text
            )),
            "windows_absolute_paths_found": len(re.findall(r"[A-Za-z]:\\\\", source_text)),
            "note": "Pattern-based scan only; not a comprehensive security, dependency-license, or legal review.",
        }

        # Read existing license/permission evidence without assuming an external reply.
        license_text = files["stage64_license_report"].read_text(encoding="utf-8", errors="replace")
        permission_text = files["stage65_permission_email"].read_text(encoding="utf-8", errors="replace")
        permission_status = (
            "Not established by the local Stage 64/65 artifacts inspected. "
            "Check for any separate owner response before external release."
        )

        # Save the rerun CSV locally only. It contains conversational text and must remain restricted.
        rerun_csv = output_dir / "stage67_v5589_rerun_predictions_300_RESTRICTED.csv"
        result.to_csv(rerun_csv, index=False, encoding="utf-8-sig")
        metrics_csv = output_dir / "stage67_recomputed_aggregate_metrics.csv"
        metrics_df.to_csv(metrics_csv, index=False, encoding="utf-8-sig")
        annotation_csv = output_dir / "stage67_annotation_sheet_audit.csv"
        pd.DataFrame(annotation_rows).to_csv(annotation_csv, index=False, encoding="utf-8-sig")
        comparison_json = output_dir / "stage67_output_comparison.json"
        comparison_json.write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")

        # Report exact, measured outcomes; do not assume the earlier 30-column claim.
        metric_lines = [
            "| Version | n | TN | FP | FN | TP | Accuracy | Precision | Recall | F1 | Five-class agreement |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for _, r in metrics_df[metrics_df["stratum"] == "ALL"].iterrows():
            metric_lines.append(
                f"| {r['version']} | {int(r['n'])} | {int(r['TN'])} | {int(r['FP'])} | "
                f"{int(r['FN'])} | {int(r['TP'])} | {r['accuracy']:.2%} | "
                f"{r['precision']:.2%} | {r['recall']:.2%} | {r['f1']:.2%} | "
                f"{r['five_class_agreement']:.2%} |"
            )

        annotation_summary = "\n".join(
            f"- Annotator {r['annotator']}: {r['rows']} rows; {r['unique_item_ids']} unique IDs; "
            f"completed labels {r['completed_function_labels']}/300; "
            f"completed binary labels {r['completed_binary_labels']}/300; "
            f"ambiguity {r['completed_ambiguity_flags']}/300; "
            f"confidence {r['completed_confidence_values']}/300; "
            f"rationales {r['completed_rationales']}/300."
            for r in annotation_rows
        )

        report = f"""# Stage 67 — Final Reproducibility and Artifact-Release Audit

**Project:** Context-Aware Identification of Proposal Functions in Hinglish Conversations<br>
**Audit timestamp:** {datetime.now().astimezone().isoformat()}<br>
**Output folder:** `{output_dir}`
**Status:** {'CONTROLLED RERUN PASSED' if wrapper_matches == 300 and comparison['exact_match_on_common_columns'] else 'REVIEW REQUIRED — SEE CHECK RESULTS'}

## 1. Executive decision

This Stage 67 rerun starts from the locally verified Stage 66 state. It re-executes the V5.5.8.9 classifier on the recovered 300 contexts, compares the new output with the archived Stage 57 output, recomputes aggregate metrics from Stage 25, checks the Stage 60 annotation sheets, and records artifact-release constraints.

It does **not** regenerate the original 300-item validation sample, rerun all four classifier implementations, establish human-gold performance, or establish dataset redistribution permission.

## 2. Controlled execution

| Check | Result |
|---|---:|
| Classifier syntax parse | {source_parse['classifier']} |
| Stage 57 runner syntax parse | {source_parse['diagnostic_runner']} |
| Stage 25 rows | {len(base)} |
| Stage 25 unique validation IDs | {base['validation_id'].nunique()} |
| Stage 25 unique conversations | {base['conversation_id'].nunique()} |
| Context rows | {len(context)} |
| Context unique validation IDs | {context['validation_id'].nunique()} |
| Context join matched | {matched_rows}/300 |
| Context join unmatched | {unmatched_rows} |
| Archived Stage 57 rows | {len(archived)} |
| Archived Stage 57 columns | {len(archived.columns)} |
| Newly generated output columns | {len(result.columns)} |
| V5.5.8.9 wrapper matches stored predictions | {wrapper_matches}/300 |
| Binary/function contract valid | {contract_valid} |
| Allowed function labels valid | {labels_valid} |
| New rerun exact on all shared archived columns | {comparison['exact_match_on_common_columns']} |
| Shared columns compared | {len(comparison['common_columns'])} |
| Changed cells in shared columns | {comparison['changed_cells_in_common_columns']} |
| Exact schema match | {comparison['exact_schema_match']} |
| Archived row order matches reconstructed input order | {identity_order_equal} |

**Column-count reconciliation:** this run reports the actual column counts read from the local Stage 57 CSV and the newly generated output. It does not hard-code the earlier 30-column claim. See `stage67_output_comparison.json` for the complete shared-column and schema comparison.

## 3. Recomputed aggregate metrics

The following metrics are recomputed from Stage 25 row-level predictions against the Stage 24 AI-assisted contextual reference. They are not human-gold metrics.

{chr(10).join(metric_lines)}

The sample is balanced by design (150 candidate-containing and 150 candidate-free examples). These values are diagnostic agreement measures on this fixed sample, not natural-prevalence estimates.

## 4. Stage 60 human annotation evidence

{annotation_summary}

- Annotator A and B item-ID sets identical: **{annotation_same_ids}**.
- Independent human annotation remains uncompleted if the fields above are blank.
- No human inter-annotator agreement, Cohen's kappa, adjudication, or human-gold classifier evaluation may be claimed unless completed annotations and adjudication evidence are supplied.
- An informal manual spot-check may be described only within the limits of its documented evidence; it is not a substitute for independent double annotation.

## 5. Dataset permission and artifact release

**Dataset permission status:** {permission_status}

Artifact handling decision:

| Artifact | Handling |
|---|---|
| Manuscript narrative and aggregate metrics | Supervisor review may be possible after disclosure and venue-rule review |
| Aggregate metrics/confusion matrices | Candidate for sharing after final terms/disclosure review |
| Stage 25 row-level comparison | Restricted pending license and disclosure review |
| Stage 57 / Stage 67 row-level predictions | Restricted; includes message/context and/or linkable row-level outputs |
| Stage 60 blind annotation sheets | Restricted; contain source conversation text |
| Raw/filtered dataset | Do not redistribute without verified terms |
| Classifier source | Code-only release may be considered after human code review and dependency/license review |
| Diagnostic runner | Code-only release only with documented input requirements and no bundled data |
| Manifests/hashes | Review for local-path/privacy leakage before sharing |

The new Stage 67 row-level rerun CSV is explicitly named `RESTRICTED` and should not be uploaded publicly or sent to a venue as a supplementary file.

## 6. Limited source-code hygiene scan

- HTTP(S) URL patterns found: {hygiene['http_urls_found']}
- Possible hard-coded secret assignment patterns found: {hygiene['possible_secret_assignment_patterns']}
- Windows absolute-path patterns found: {hygiene['windows_absolute_paths_found']}

This is a limited pattern-based scan, not a comprehensive security, dependency-license, or legal review. Python AST parsing confirms syntax only.

## 7. Reproducibility boundaries

This audit can establish:
- controlled execution of the recovered V5.5.8.9 wrapper on the recovered 300 contexts;
- record alignment between Stage 25 and the context file;
- agreement/disagreement between the new output and archived Stage 57 output on shared columns;
- recomputation of aggregate metrics from recovered Stage 25 row-level predictions;
- the current completion state of the Stage 60 annotation templates.

This audit cannot establish:
- exact regeneration of the original FV sample from the source population;
- the original sampling algorithm, seed application, or ordering;
- fresh execution of V5.5.7, V5.5.8.7, or V5.5.8.8;
- independent human annotation or human-gold performance;
- dataset license or permission to redistribute data or derivatives;
- production readiness or generalization beyond this diagnostic sample.

## 8. Source fingerprints

| Input | Relative path | SHA-256 |
|---|---|---|
"""
        for key in (
            "classifier", "diagnostic_runner", "stage25_comparison", "context",
            "stage57_archived_output", "annotator_a", "annotator_b",
            "stage66_manifest", "stage64_license_report", "stage65_permission_email",
        ):
            h = hashes[key]
            report += f"| {key} | `{h['path_relative_to_project']}` | `{h['sha256']}` |\n"

        report += f"""
## 9. Final decision

**Stage 67 rerun {'passed its controlled checks' if wrapper_matches == 300 and comparison['exact_match_on_common_columns'] and contract_valid and labels_valid else 'requires review'}.**

The V5.5.8.9 rerun matched {wrapper_matches}/300 stored wrapper outputs. The archived-output comparison found {comparison['changed_cells_in_common_columns']} changed cells across {len(comparison['common_columns'])} shared columns. Interpret all metrics as agreement with the AI-assisted reference. Human validation remains pending unless completed independent annotations are subsequently supplied. Public release of row-level/context-bearing artifacts remains restricted pending verified dataset terms and permission.
"""

        report_path = output_dir / "stage67_reproducibility_artifact_audit_report.md"
        report_path.write_text(report, encoding="utf-8")

        # Add a Stage 67 section to a copy of the Stage 66 manuscript; never edit Stage 66.
        paper_source = files["stage66_paper"].read_text(encoding="utf-8")
        insertion = f"""
## 11. Reproducibility and Artifact-Release Audit

A Stage 67 audit re-executed the V5.5.8.9 classifier wrapper on the recovered 300 validation contexts using the locally preserved Stage 25 comparison and context artifacts. The new execution processed {len(result)} records, with {matched_rows} one-to-one context matches and {unmatched_rows} unmatched records. The wrapper reproduced {wrapper_matches} of the 300 stored V5.5.8.9 function, binary, and ambiguity outputs. The newly generated output contained {len(result.columns)} columns; the archived Stage 57 output contained {len(archived.columns)} columns. The comparison checked {len(comparison['common_columns'])} shared columns and found {comparison['changed_cells_in_common_columns']} changed cells. The exact schema match was {comparison['exact_schema_match']}.

The aggregate metrics were recomputed from the recovered Stage 25 row-level predictions against the Stage 24 AI-assisted contextual reference. These values remain AI-reference agreement metrics, not performance against human gold labels. The 300-example sample remains balanced by design and does not estimate natural corpus prevalence.

Stage 67 also re-inspected the two Stage 60 blind annotation sheets. Annotator A and B item-ID sets were identical: {annotation_same_ids}. The current audit found completed function labels of {annotation_rows[0]['completed_function_labels']}/300 for A and {annotation_rows[1]['completed_function_labels']}/300 for B. Completed independent human annotation, adjudication, inter-annotator agreement, Cohen's kappa, and human-gold evaluation must not be claimed unless supported by later completed annotation evidence.

The Stage 67 rerun does not regenerate the original 300-item validation sample, recover the original sampling generator, rerun all four classifier versions, establish dataset redistribution permission, or prove generalization. Row-level comparison and context-bearing files remain restricted pending license and disclosure review. Dataset-owner permission was not established by the local Stage 64/65 artifacts inspected in this run; any separate owner response must be reviewed before external release.

This audit is a controlled repeatability and artifact-handling check. V5.5.8.9 remains a leading experimental candidate on the recovered diagnostic sample, not a human-validated winner, production-ready system, or proven generalizable classifier.

"""
        if "\n## References\n" in paper_source:
            paper_updated = paper_source.replace("\n## References\n", "\n" + insertion + "## References\n", 1)
        else:
            paper_updated = paper_source.rstrip() + "\n\n" + insertion
        paper_path = output_dir / "stage67_reproducibility_audited_research_paper.md"
        paper_path.write_text(paper_updated, encoding="utf-8")

        # Manifest: values measured during this execution, not copied from the old Stage 67 record.
        manifest = {
            "stage": 67,
            "title": "Final Reproducibility and Artifact-Release Audit",
            "run_timestamp": datetime.now().astimezone().isoformat(),
            "status": (
                "CONTROLLED RERUN PASSED"
                if wrapper_matches == 300 and comparison["exact_match_on_common_columns"]
                and contract_valid and labels_valid
                else "REVIEW REQUIRED"
            ),
            "execution": {
                "stage25_rows": len(base),
                "context_rows": len(context),
                "context_matched_rows": matched_rows,
                "context_unmatched_rows": unmatched_rows,
                "archived_stage57_rows": len(archived),
                "archived_stage57_columns": len(archived.columns),
                "new_output_rows": len(result),
                "new_output_columns": len(result.columns),
                "shared_columns_compared": len(comparison["common_columns"]),
                "changed_cells_in_shared_columns": comparison["changed_cells_in_common_columns"],
                "exact_match_on_shared_columns": comparison["exact_match_on_common_columns"],
                "exact_schema_match": comparison["exact_schema_match"],
                "wrapper_matches_recorded_v5589": wrapper_matches,
                "binary_contract_valid": contract_valid,
                "allowed_function_labels_valid": labels_valid,
                "identity_order_equal": identity_order_equal,
            },
            "metrics_reference": "Stage 24 AI-assisted contextual reference; not human gold",
            "independent_annotation_sheets_fully_labeled": all(
                r["completed_function_labels"] == r["rows"]
                and r["completed_binary_labels"] == r["rows"]
                for r in annotation_rows
            ),
            "human_validation_completed": False,
            "human_validation_note": (
                "This audit does not mark human validation complete. Full independent labels, "
                "agreement analysis, and adjudication must be evaluated separately."
            ),
            "annotator_id_sets_identical": annotation_same_ids,
            "annotator_audit": annotation_rows,
            "dataset_permission_established_by_local_stage64_65_artifacts": False,
            "original_sample_regenerated": False,
            "all_four_versions_freshly_rerun": False,
            "public_release_approved": False,
            "artifact_note": "Stage 67 row-level CSV contains conversation text/context and is restricted.",
            "source_parse": source_parse,
            "hygiene_scan": hygiene,
            "input_hashes": hashes,
            "outputs": {},
        }

        output_files = [
            report_path, paper_path, rerun_csv, metrics_csv, annotation_csv, comparison_json
        ]
        for path in output_files:
            manifest["outputs"][path.name] = {
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }

        manifest_path = output_dir / "stage67_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

        docx_report = output_dir / "stage67_reproducibility_artifact_audit_report.docx"
        docx_paper = output_dir / "stage67_reproducibility_audited_research_paper.docx"
        docx_report_created = write_docx_if_available(report, docx_report, "Stage 67 Reproducibility and Artifact-Release Audit")
        docx_paper_created = write_docx_if_available(paper_updated, docx_paper, "Stage 67 Audited Research Paper")

        # A small output inventory makes it easy to confirm exactly what was created.
        inventory = []
        for path in sorted(output_dir.iterdir()):
            if path.is_file():
                inventory.append({
                    "name": path.name,
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                })
        (output_dir / "stage67_output_inventory.json").write_text(
            json.dumps(inventory, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        print("\n=== STAGE 67 AUDIT FINISHED ===")
        print("Rows processed:", len(result))
        print("Context matches:", f"{matched_rows}/300")
        print("V5.5.8.9 wrapper matches:", f"{wrapper_matches}/300")
        print("Archived Stage 57 columns:", len(archived.columns))
        print("New Stage 67 output columns:", len(result.columns))
        print("Shared columns compared:", len(comparison["common_columns"]))
        print("Changed cells:", comparison["changed_cells_in_common_columns"])
        print("Exact match on shared columns:", comparison["exact_match_on_common_columns"])
        print("Human validation completed:", manifest["human_validation_completed"])
        print("DOCX report created:", docx_report_created)
        print("DOCX paper created:", docx_paper_created)
        print("\nOutput folder:")
        print(output_dir)
        print("\nIMPORTANT: Do not publicly share the file ending in _RESTRICTED.csv.")
        return 0

    except Exception:
        # Keep any partial audit output for diagnosis; never delete or modify inputs.
        error_path = output_dir / "stage67_execution_error.txt"
        error_path.write_text(traceback.format_exc(), encoding="utf-8")
        print("\nSTAGE 67 STOPPED — no source files were modified.")
        print("Error details saved to:", error_path)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
