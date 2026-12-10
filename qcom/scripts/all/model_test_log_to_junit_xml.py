#!/usr/bin/env python3
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import argparse
import logging
import platform
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Literal

StatusT = Literal["notrun", "run"]
ResultT = Literal["complete", "skipped", "suppressed"]

# DISABLED_ --> notrun, suppressed
# GTEST_SKIP() --> run, skipped
# failed test --> run, complete, has <failure message="..." type=""><![CDATA[...]]></failure> subelement


class TestCase:
    """The result of a single unit test instance, e.g., a model run with a specific set of inputs."""

    def __init__(
        self,
        suite_name: str,
        name: str,
        file: Path,
    ) -> None:
        self.suite_name = suite_name
        self.name = name
        self.file = file
        self.status: StatusT = "run"
        self.result: ResultT = "complete"
        self.failure_messages: list[str] = []

    @property
    def is_disabled(self) -> bool:
        return self.status == "notrun"

    @property
    def is_failure(self) -> bool:
        return len(self.failure_messages) > 0

    @property
    def is_skipped(self) -> bool:
        return self.result == "skipped"

    def to_xml(self) -> ET.Element:
        """Get a JUnit XML representation of this test case."""
        xml = ET.Element(
            "testcase",
            {
                "name": self.name,
                "file": str(self.file).replace("\\", "/"),
                # line
                "status": self.status,
                "result": self.result,
                "time": "0.",
                # timestamp
                "classname": self.suite_name.replace("\\", "/"),
            },
        )

        if self.is_failure:
            ET.SubElement(xml, "failure", {"message": "\n".join(self.failure_messages), "type": ""})
        return xml


class TestSuite:
    """A collection of TestCases."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.cases: dict[str, TestCase] = {}

    @property
    def is_disabled(self) -> bool:
        return any(c.is_disabled for c in self.cases.values())

    @property
    def is_failure(self) -> bool:
        return any(c.is_failure for c in self.cases.values())

    def to_xml(self) -> ET.Element:
        """Get a JUnit XML representation of this test suite."""
        xml = ET.Element(
            "testsuite",
            {
                "name": self.name.replace("\\", "/"),
                "tests": str(len(self.cases)),
                "failures": str(sum(c.is_failure for c in self.cases.values())),
                "disabled": str(sum(c.is_disabled for c in self.cases.values())),
                "skipped": str(sum(c.is_skipped for c in self.cases.values())),
                # errors
                "time": "0.",
                # timestamp
            },
        )
        for case in self.cases.values():
            xml.append(case.to_xml())
        return xml


def parse(log_path: Path) -> list[TestSuite]:
    """Parse the model test runner's log into JUnit-compatible test objets."""
    load_exp = re.compile(r"^Load Test Case: ([-\\.\w]+) in (.*)$")
    end_of_suite_exp = re.compile(r"^result:\s*$")
    errors_with_messages = [
        re.compile(r".* RunImpl] ([-\\.\w]+):(.*)"),
        re.compile(r".* operator\(\)] ([-\\.\w]+):Non-zero status code .* Status Message: (.*)"),
    ]
    errors_without_messages = [
        re.compile(r"test ([-\\.\w]+) failed, please fix it"),
    ]

    log_encoding = "utf-16" if platform.uname().system == "Windows" else "utf-8"

    test_suites: list[TestSuite] = []

    test_suite: TestSuite | None = None
    has_result = False
    lines = iter(log_path.read_text(encoding=log_encoding).splitlines())
    for line in lines:
        if (x := load_exp.match(line)) is not None:
            case, test_dir_str = x.groups()
            test_dir = Path(test_dir_str)
            suite_name = str(test_dir.parent)
            model_path = test_dir / f"{case}.onnx"
            if test_suite is None:
                test_suite = TestSuite(suite_name)
            test_suite.cases[case] = TestCase(suite_name, case, model_path)
            continue
        if end_of_suite_exp.match(line) is not None:
            has_result = True
            if test_suite is None:
                if next(lines, "").strip() != "Models: 0" or next(lines, "").strip() != "Total test cases: 0":
                    raise ValueError(f"Result summary without loaded models in {log_path}")
                logging.warning("No models were executed in %s", log_path)
                continue
            test_suites.append(test_suite)
            test_suite = None
            continue
        for exp in errors_with_messages:
            if (x := exp.match(line)) is not None:
                assert test_suite is not None, "test_suite is none"
                test_suite.cases[x.group(1)].failure_messages.append(x.group(2))
        for exp in errors_without_messages:
            if (x := exp.match(line)) is not None:
                assert test_suite is not None, "test_suite is none"
                test_suite.cases[x.group(1)].failure_messages.append(line)
    if test_suite is not None:
        raise ValueError(f"Incomplete model test results in {log_path}: missing result summary")
    if not has_result:
        raise ValueError(f"No model test results found in {log_path}")
    return test_suites


def main(log_path: Path) -> None:
    test_suites = parse(log_path)
    xml = ET.Element(
        "testsuites",
        attrib={
            "name": f"{log_path.stem}",
            "tests": str(len(test_suites)),
            "failures": str(sum(ts.is_failure for ts in test_suites)),
            "disabled": str(sum(ts.is_disabled for ts in test_suites)),
            # errors
            "time": "0.",
        },
    )
    for test_suite in test_suites:
        subtree = test_suite.to_xml()
        xml.append(subtree)
    ET.indent(xml)
    xml_bytes: bytes = ET.tostring(xml, encoding="UTF-8", xml_declaration=True)
    print(xml_bytes.decode())


if __name__ == "__main__":
    log_format = "[%(asctime)s] [model_test_log_to_junit.py] [%(levelname)s] %(message)s"
    logging.basicConfig(level=logging.DEBUG, format=log_format, force=True)

    parser = argparse.ArgumentParser(description="Convert a onnxruntime_plugin_ep_onnx_test log to JUnit XML.")

    parser.add_argument("log_path", type=Path, help="Path to a onnxruntime_plugin_ep_onnx_test log.")

    args = parser.parse_args()

    main(args.log_path)
