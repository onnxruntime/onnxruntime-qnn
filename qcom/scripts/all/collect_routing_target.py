# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Capture build versions and observed target Accuracy evidence for shadow routing."""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path


def identity() -> dict:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    return {
        "source_commit_sha": commit,
        "workflow_sha": os.environ.get("GITHUB_SHA"),
        "repository": os.environ.get("GITHUB_REPOSITORY"),
        "workflow_ref": os.environ.get("GITHUB_WORKFLOW_REF"),
        "run_id": os.environ.get("GITHUB_RUN_ID"),
        "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
    }


def collect_build(bin_dir: Path) -> dict:
    resolver = Path(__file__).with_name("resolve_tool_versions.sh")
    bash = "bash"
    if sys.platform == "win32":
        # On Windows build runners git.exe is on PATH, but Git Bash is not.
        program_files = os.environ.get("PROGRAMW6432") or os.environ["PROGRAMFILES"]
        bash = str(Path(program_files) / "Git" / "bin" / "bash.exe")
    process = subprocess.run(
        [bash, resolver.as_posix(), f"--bin-dir={bin_dir.as_posix()}", "both"],
        capture_output=True,
        text=True,
        check=False,
    )
    versions = dict(line.split("=", 1) for line in process.stdout.splitlines() if "=" in line)
    return {
        "schema_version": 1,
        "identity": identity(),
        "qairt_version": versions.get("qairt"),
        "ort_version": versions.get("ort"),
    }


def read_provider_shard(path: Path) -> dict[str, str]:
    root = ET.parse(path).getroot()
    if root.tag != "testsuites" or root.get("name") != "AllTests":
        raise ValueError("Expected a GoogleTest execution report")
    declared_tests = int(root.attrib["tests"])
    if declared_tests <= 0:
        raise ValueError("Provider shard contains no reported tests")

    outcomes = {}
    reported_tests = 0
    for suite in root.findall("testsuite"):
        suite_name = suite.attrib["name"]
        declared = int(suite.attrib["tests"])
        rows = suite.findall("testcase")
        # GoogleTest emits unnamed ad-hoc failures outside the registered test counts.
        tests = [
            case
            for case in rows
            if not (case.get("name") == "" and case.get("classname") == "" and case.find("failure") is not None)
        ]
        if suite_name == "NonTestSuiteFailure" and declared == 1 and len(rows) == 1 and not tests:
            continue
        if not suite_name or not tests or len(tests) != declared:
            raise ValueError(f"Provider suite {suite_name!r}: declares {declared} tests, found {len(tests)}")
        reported_tests += len(tests)
        for case in tests:
            name = case.attrib["name"]
            status = (case.get("status"), case.get("result"))
            if not name or status not in (("run", "completed"), ("run", "skipped"), ("notrun", "suppressed")):
                raise ValueError(f"Invalid GoogleTest testcase in suite {suite_name!r}: {name!r}")
            if not suite_name.startswith("QnnAcc_"):
                continue
            case_id = f"{suite_name}.{name}"
            if case_id in outcomes:
                raise ValueError(f"Duplicate target testcase: {case_id}")
            passed = status == ("run", "completed") and all(
                case.find(tag) is None for tag in ("failure", "error", "skipped")
            )
            outcomes[case_id] = "passed" if passed else "not_passed"

    if reported_tests != declared_tests:
        raise ValueError(f"Provider shard declares {declared_tests} tests, found {reported_tests}")
    return outcomes


def collect_evidence(build_context: Path, reports_dir: Path, started: Path, expected_reports: list[str]) -> dict:
    try:
        build = json.loads(build_context.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        build = {}
    if not isinstance(build, dict):
        build = {}
    start_time = float(started.read_text(encoding="utf-8"))
    cases = {}
    arches = set()
    errors = []
    # Check the complete provider report set, not just whichever shards survived.
    if not expected_reports:
        errors.append("Expected provider reports are missing")
    for name in expected_reports:
        paths = sorted(reports_dir.rglob(name))
        if len(paths) != 1:
            errors.append(f"Expected provider report is missing or ambiguous: {name}")
            continue
        path = paths[0]
        if path.stat().st_mtime < start_time:
            errors.append(f"Expected provider report is stale: {name}")
            continue
        try:
            shard = read_provider_shard(path)
            duplicates = cases.keys() & shard.keys()
            if duplicates:
                raise ValueError(f"Duplicate target testcase: {min(duplicates)}")
            cases.update(shard)
        except (OSError, ET.ParseError, KeyError, ValueError) as error:
            errors.append(f"Invalid provider report {name}: {error}")
    for path in reports_dir.rglob("LastTest.log"):
        if path.stat().st_mtime >= start_time:
            arches.update(int(value) for value in re.findall(r"HTP arch:\s*(\d+)", path.read_text(errors="replace")))
    if not cases:
        errors.append("No fresh Accuracy testcase reports")
    if len(arches) != 1:
        errors.append("Target HTP architecture is missing or ambiguous")
    return {
        "schema_version": 1,
        "identity": identity(),
        "build": build,
        "target_platform": "windows-arm64",
        "target_htp_arch": next(iter(arches)) if len(arches) == 1 else None,
        "accuracy_outcomes": cases,
        "evidence_complete": not errors,
        "expected_reports": expected_reports,
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--bin-dir", type=Path)
    modes.add_argument("--mark-start", action="store_true")
    modes.add_argument("--build-context", type=Path)
    parser.add_argument("--reports-dir", type=Path)
    parser.add_argument("--started", type=Path)
    parser.add_argument("--expected-report", action="append", default=[])
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.unlink(missing_ok=True)
    if args.mark_start:
        args.output.write_text(str(time.time()), encoding="utf-8")
        return
    if args.bin_dir:
        result = collect_build(args.bin_dir)
    else:
        if args.reports_dir is None or args.started is None or not args.expected_report:
            parser.error("Evidence capture requires --reports-dir, --started and --expected-report")
        result = collect_evidence(args.build_context, args.reports_dir, args.started, args.expected_report)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
