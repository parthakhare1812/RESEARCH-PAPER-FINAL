from __future__ import annotations
import importlib.util
from pathlib import Path
import pandas as pd
import json

HERE = Path(__file__).resolve().parent
CLASSIFIER = HERE / "run_v5_5_8_9_classifier.py"
LEGACY_SUITE = HERE / "test_v5_5_8_8_regression_suite.py"
SYNTHETIC_CSV = HERE / "stage18_synthetic_regression_cases_20.csv"

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module

clf = load_module("v5589_candidate", CLASSIFIER)
legacy = load_module("legacy_v5588_suite", LEGACY_SUITE)

print("=== INHERITED V5.5.8.7 TESTS ===")
clf.run_v5587_regression_tests()

print("\\n=== EXISTING 35 V5.5.8.8 TARGET CASES ===")
legacy_passed = 0
legacy_failed = []
for cid, message, previous, following, expected, rationale in legacy.CASES:
    row = {
        "message": message, "previous_message": previous, "next_message": following,
        "proposal_function_v5_5_7": "Other",
        "proposal_indicator_v5_5_7": 0,
        "proposal_ambiguous_v5_5_7": False,
    }
    actual = clf.classify_v5_5_8_9(row)
    if actual[0] == expected and actual[1] == int(expected == "Proposal"):
        legacy_passed += 1
    else:
        legacy_failed.append({"id":cid,"expected":expected,"actual":actual[0],"binary":actual[1],"reason":actual[2]})
print(f"Existing target cases: {legacy_passed}/{len(legacy.CASES)} passed.")

print("\\n=== STAGE 18 SYNTHETIC CASES ===")
tests = pd.read_csv(SYNTHETIC_CSV).fillna("")
passed = 0
failed = []
invalid = []
allowed = {"Proposal","Acceptance","Commitment","Conversational Transition","Other"}
for _, item in tests.iterrows():
    row = {
        "message": item["message"], "previous_message": item["previous_message"],
        "next_message": item["next_message"],
        "proposal_function_v5_5_7": "Other",
        "proposal_indicator_v5_5_7": 0,
        "proposal_ambiguous_v5_5_7": False,
    }
    actual = clf.classify_v5_5_8_9(row)
    valid = actual[0] in allowed and actual[1] in (0,1) and actual[1] == int(actual[0] == "Proposal") and isinstance(actual[3], bool)
    if not valid:
        invalid.append({"id":item["test_id"],"output":actual})
    if valid and actual[0] == item["expected_function_label"] and actual[1] == int(item["expected_binary_label"]):
        passed += 1
    else:
        failed.append({"id":item["test_id"],"expected":item["expected_function_label"],"actual":actual[0],"binary":actual[1],"reason":actual[2],"valid":valid})
print(f"Synthetic cases: {passed}/{len(tests)} passed; invalid outputs: {len(invalid)}.")

gate = legacy_passed == len(legacy.CASES) and passed == len(tests) and not invalid
result = {
    "version":"V5.5.8.9 experimental candidate",
    "inherited_tests":"13/13 (executed by run_v5587_regression_tests)",
    "existing_target_cases":{"passed":legacy_passed,"total":len(legacy.CASES),"failures":legacy_failed},
    "synthetic_cases":{"passed":passed,"total":len(tests),"failures":failed},
    "invalid_outputs":invalid,
    "synthetic_release_gate_passed":gate,
    "limitation":"Synthetic regression conformance only; not human validation or classifier accuracy."
}
(HERE/"stage20_v5_5_8_9_test_results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
print("\\nSYNTHETIC REGRESSION GATE:", "PASS" if gate else "FAIL")
print("This is not a research-performance or release-validation result.")
if not gate:
    raise SystemExit(1)
