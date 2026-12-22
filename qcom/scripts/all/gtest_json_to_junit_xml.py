# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Publish GTest JSON results and observed routing skips as JUnit XML."""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from export_accuracy_routing import read_snapshot_report


def convert_report(
    source: Path, output: Path, routing: Path | None = None, additional_input: Path | None = None
) -> None:
    output.unlink(missing_ok=True)
    suites: dict[str, dict[str, dict]] = {}
    for input_path in (source, additional_input):
        if input_path is None or not input_path.exists():
            continue
        for suite in read_snapshot_report(input_path)["testsuites"]:
            name = suite["name"]
            cases = suites.setdefault(name, {})
            for case in suite.get("testsuite", []):
                if case["name"] in cases:
                    raise ValueError("Duplicate GTest testcase")
                cases[case["name"]] = case
    if routing is not None and routing.exists():
        result = json.loads(routing.read_text(encoding="utf-8"))
        if result.get("selection_complete") is True:
            decisions = [(case, "accuracy_test_id") for case in result["accuracy_decisions"]]
            decisions += [(case, "integration_test_id") for case in result.get("integration_decisions", [])]
            for decision, field in decisions:
                if decision.get("runner_action") != "skip":
                    continue
                suite, name = decision[field].split(".", 1)
                suites.setdefault(suite, {}).setdefault(
                    name,
                    {
                        "name": name,
                        "status": "NOTRUN",
                        "result": "SKIPPED",
                        "skip_reason": "Target execution skipped by trusted matching Snapshot evidence.",
                    },
                )
    if not any(suites.values()):
        return  # Missing execution evidence is not a passing empty report.
    root = ET.Element("testsuites", name="AllTests")
    for suite_name, cases in suites.items():
        suite = ET.SubElement(root, "testsuite", name=suite_name)
        for name, case in cases.items():
            duration = float(str(case.get("time", "0")).removesuffix("s"))
            node = ET.SubElement(
                suite,
                "testcase",
                name=name,
                classname=suite_name,
                status=str(case.get("status", "NOTRUN")).lower(),
                result=str(case.get("result", "SKIPPED")).lower(),
                time=str(duration),
            )
            for key in ("file", "line"):
                if key in case:
                    node.set(key, str(case[key]))
            failures = case.get("failures", [])
            if not isinstance(failures, list):
                raise ValueError("Malformed GTest failures")
            for failure in failures:
                message = failure["failure"]
                if not isinstance(message, str):
                    raise ValueError("Malformed GTest failure message")
                ET.SubElement(node, "failure", message=message).text = message
            if not failures and (case.get("status") != "RUN" or case.get("result") != "COMPLETED"):
                ET.SubElement(
                    node, "skipped", message=case.get("skip_reason", "GTest skipped or did not run this case.")
                )
        suite.set("tests", str(len(cases)))
        suite.set("failures", str(sum(case.find("failure") is not None for case in suite.findall("testcase"))))
        suite.set("skipped", str(len(suite.findall("testcase/skipped"))))
        suite.set("errors", "0")
        suite.set("time", str(sum(float(case.get("time", "0")) for case in suite.findall("testcase"))))
    for key in ("tests", "failures", "skipped", "errors", "time"):
        root.set(key, str(sum(float(suite.get(key)) if key == "time" else int(suite.get(key)) for suite in root)))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    ET.indent(root)
    ET.ElementTree(root).write(temporary, encoding="utf-8", xml_declaration=True)
    temporary.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--routing", type=Path)
    parser.add_argument("--additional-input", type=Path)
    args = parser.parse_args()
    convert_report(args.input, args.output, args.routing, args.additional_input)


if __name__ == "__main__":
    main()
