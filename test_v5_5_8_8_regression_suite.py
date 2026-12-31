"""
V5.5.8.8 expanded behavioral regression suite.

This suite imports the frozen V5.5.8.7 implementation without modifying it.
The 13 inherited V5.5.8.7 tests are run unchanged. The additional cases are
the target behavioral contract for V5.5.8.8.

Run:
    python test_v5_5_8_8_regression_suite.py

A failure against V5.5.8.7 is an expected diagnostic result: these tests are
designed to expose behaviors that V5.5.8.8 must correct. Do not edit the
frozen V5.5.8.7 runner to make these tests pass.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

FROZEN_RUNNER = Path(__file__).with_name("run_v5_5_8_7_fresh_validation.py")
if not FROZEN_RUNNER.exists():
    raise FileNotFoundError(
        "Place this test file beside run_v5_5_8_7_fresh_validation.py"
    )

spec = importlib.util.spec_from_file_location("frozen_v5587", FROZEN_RUNNER)
v5587 = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(v5587)

# Each case: id, message, previous, next, expected five-way label, rationale.
# The baseline V5.5.7 fields are neutral Other/0 so the test focuses on the
# V5.5.8.7 semantic rules rather than legacy labels.
CASES = [
    # R1 — "चलो"/"let's" is not sufficient by itself.
    ("R1-01", "चलो कहीं घूमने चलते हैं", "", "", "Proposal", "specific joint activity"),
    ("R1-02", "चलो फिर मॉल चलें", "", "", "Proposal", "specific destination"),
    ("R1-03", "चलो कल मिलते हैं", "", "", "Proposal", "specific meeting plan"),
    ("R1-04", "चलो पैदल चलें क्या?", "", "", "Proposal", "actionable alternative question"),
    ("R1-05", "चलो देखते हैं", "", "", "Other", "idiomatic wait-and-see"),
    ("R1-06", "चलो कुछ करें", "", "", "Other", "no identifiable action"),
    ("R1-07", "चलो next part का इंतजार करें", "", "", "Other", "non-proposal waiting statement"),
    ("R1-08", "चलो, अब कल बात करते हैं", "", "", "Conversational Transition", "postponing conversation"),

    # R2 — acceptance of an existing plan has precedence over action wording.
    ("R2-01", "अच्छा सुझाव है ब्रो, चलो ऐसा ही करते हैं", "कल मॉल चलते हैं?", "", "Acceptance", "accepts prior suggestion"),
    ("R2-02", "ठीक है मैं तैयार हूँ, चलो शुरू करें", "अब presentation शुरू करें?", "", "Acceptance", "accepts prior plan"),
    ("R2-03", "Okay done, now let's go pay", "We have selected this item; payment is next.", "", "Acceptance", "executes finalized choice"),
    ("R2-04", "हाँ, यही plan सही है", "कल सुबह library में मिलें?", "", "Acceptance", "approval of existing proposal"),
    ("R2-05", "ठीक है, और उसके बाद फिल्म भी देखते हैं", "पहले dinner कर लेते हैं?", "", "Proposal", "acceptance plus new distinct proposal"),

    # R3 — personal commitments versus advice/proposals.
    ("R3-01", "मैं try करूँगा", "", "", "Commitment", "speaker's own intention"),
    ("R3-02", "मैं तुम्हारी मदद कर दूंगा", "", "", "Commitment", "speaker's promise"),
    ("R3-03", "मैं कल आऊंगा", "", "", "Commitment", "first-person future intention"),
    ("R3-04", "तुम एक बार try कर सकते हो", "", "", "Proposal", "recommendation to other person"),
    ("R3-05", "तुम्हें वहाँ जाना चाहिए", "", "", "Proposal", "actionable advice"),
    ("R3-06", "चलो बाहर चलते हैं, मैं टिकट बुक कर लूंगा", "", "", "Proposal", "new joint plan plus personal commitment"),

    # R4 — indirect and question-form suggestions.
    ("R4-01", "चलो let's grab lunch और discuss", "", "", "Proposal", "concrete collaborative activity"),
    ("R4-02", "चलो let's discuss इस पर और detail में", "", "", "Proposal", "specific next step"),
    ("R4-03", "तुम एक बार वहाँ try कर सकते हो", "", "", "Proposal", "indirect recommendation"),
    ("R4-04", "क्या हम इसको कल साथ में पूरा कर सकते हैं?", "", "", "Proposal", "question functioning as invitation"),
    ("R4-05", "क्या समय हुआ है?", "", "", "Other", "information-seeking question"),

    # R5 — abstract encouragement versus actionable advice.
    ("R5-01", "positive soch रखो", "", "", "Other", "abstract encouragement"),
    ("R5-02", "stay optimistic", "", "", "Other", "abstract encouragement"),
    ("R5-03", "तुम्हें रोज़ अभ्यास करना चाहिए", "", "", "Proposal", "specific actionable advice"),
    ("R5-04", "चलो देखते हैं क्या होता है", "", "", "Other", "idiomatic uncertainty"),
    ("R5-05", "अपना resume आज update करो और मुझे भेजो", "", "", "Proposal", "specific actionable instruction"),

    # Context pairs — same current message, different prior context.
    ("CTX-01", "ठीक है, चलो ऐसा करते हैं", "कल मॉल चलते हैं?", "", "Acceptance", "accepts existing proposal"),
    ("CTX-02", "ठीक है, चलो ऐसा करते हैं", "मुझे समझ नहीं आ रहा अब क्या करें", "", "Proposal", "introduces a new joint action after open prompt"),
    ("CTX-03", "चलो कल मिलते हैं", "", "", "Proposal", "new meeting suggestion without prior plan"),
    ("CTX-04", "चलो कल मिलते हैं", "हाँ, कल मिलते हैं", "", "Acceptance", "confirms already proposed meeting"),

    # Missing-context safety.
    ("CTX-05", "हाँ, बिल्कुल ठीक है", "", "", "Other", "agreement without identifiable prior proposal"),
    ("CTX-06", "मैं कर लूंगा", "", "", "Commitment", "first-person commitment with no context"),
]

def main():
    # The original 13 V5.5.8.7 regression cases remain unchanged and are
    # executed directly from the frozen source.
    v5587.run_v5587_regression_tests()

    passed = 0
    failed = []
    invalid_outputs = []
    for case_id, message, previous, following, expected, rationale in CASES:
        row = {
            "message": message,
            "previous_message": previous,
            "next_message": following,
            "proposal_function_v5_5_7": "Other",
            "proposal_indicator_v5_5_7": 0,
            "proposal_ambiguous_v5_5_7": False,
        }
        actual = v5587.classify_v5_5_8_7(row)
        function, binary, reason, ambiguous = actual
        if function not in {
            "Proposal", "Acceptance", "Commitment",
            "Conversational Transition", "Other"
        } or binary not in (0, 1) or binary != int(function == "Proposal") or not isinstance(ambiguous, bool):
            invalid_outputs.append((case_id, actual))
        if function == expected and binary == int(expected == "Proposal"):
            passed += 1
        else:
            failed.append({
                "case_id": case_id,
                "expected": expected,
                "actual": function,
                "binary": binary,
                "reason": reason,
                "ambiguous": ambiguous,
                "rationale": rationale,
                "message": message,
                "previous_message": previous,
            })

    print("\nV5.5.8.8 target suite against frozen V5.5.8.7")
    print("New target cases:", len(CASES))
    print("Target cases matching:", passed)
    print("Target cases failing:", len(failed))
    print("Invalid output-contract cases:", len(invalid_outputs))
    print("Target pass rate: {:.1f}%".format(100 * passed / len(CASES)))

    if invalid_outputs:
        print("\nINVALID OUTPUTS")
        for item in invalid_outputs:
            print(item)

    if failed:
        print("\nEXPECTED TARGET GAPS TO ADDRESS IN V5.5.8.8")
        for item in failed:
            print(
                f"{item['case_id']} | expected={item['expected']} "
                f"| actual={item['actual']} | binary={item['binary']} "
                f"| ambiguous={item['ambiguous']} | {item['message']}"
            )

    print("\nNOTE: This is a target-suite diagnostic, not a release pass.")
    print("The frozen V5.5.8.7 file was imported read-only and not modified.")
    print("A V5.5.8.8 implementation must pass all target cases and all 13 inherited tests.")

if __name__ == "__main__":
    main()
