# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import json
import xml.etree.ElementTree as ET

import pytest
from gtest_json_to_junit_xml import convert_report


def test_pass_failure_skip_and_disabled_results_are_preserved(tmp_path):
    source = tmp_path / "gtest.json"
    source.write_text(
        json.dumps(
            {
                "testsuites": [
                    {
                        "name": "QnnSnapshot_Clip_OpBuilderTest",
                        "testsuite": [
                            {
                                "name": "Pass",
                                "status": "RUN",
                                "result": "COMPLETED",
                                "time": "0.125s",
                                "file": "test.cc",
                                "line": 12,
                            },
                            {
                                "name": "Drift",
                                "status": "RUN",
                                "result": "COMPLETED",
                                "failures": [
                                    {"failure": "QNN_SNAPSHOT_DRIFT <difference>"},
                                    {"failure": "second assertion"},
                                ],
                            },
                            {"name": "Missing", "status": "RUN", "result": "SKIPPED"},
                            {"name": "Disabled", "status": "NOTRUN", "result": "SUPPRESSED"},
                        ],
                    }
                ]
            }
        )
    )
    original = source.read_bytes()
    output = tmp_path / "report.xml"

    convert_report(source, output)

    root = ET.parse(output).getroot()
    assert root.get("tests") == "4"
    assert root.get("failures") == "1"  # assertions are not separate failing tests
    assert root.get("skipped") == "2"
    assert float(root.get("time")) == 0.125
    cases = {case.get("name"): case for case in root.findall("testsuite/testcase")}
    assert cases["Pass"].get("file") == "test.cc"
    assert cases["Pass"].get("line") == "12"
    assert cases["Drift"].find("failure").get("message") == "QNN_SNAPSHOT_DRIFT <difference>"
    assert cases["Missing"].find("skipped") is not None
    assert cases["Disabled"].find("skipped") is not None
    assert source.read_bytes() == original


@pytest.mark.parametrize("has_execution", [False, True])
def test_routed_skips_are_reported_without_inventing_execution(tmp_path, has_execution):
    source = tmp_path / "gtest.json"
    if has_execution:
        source.write_text(
            json.dumps(
                {
                    "testsuites": [
                        {
                            "name": "QnnAcc_Clip_AccuracyTest",
                            "testsuite": [
                                {"name": "Executed", "status": "RUN", "result": "COMPLETED"},
                            ],
                        }
                    ]
                }
            )
        )
    routing = tmp_path / "routing.json"
    routing.write_text(
        json.dumps(
            {
                "selection_complete": True,
                "accuracy_decisions": [
                    {"accuracy_test_id": "QnnAcc_Clip_AccuracyTest.Routed", "runner_action": "skip"},
                    {"accuracy_test_id": "QnnAcc_Clip_AccuracyTest.Unobserved", "runner_action": "run"},
                ],
            }
        )
    )
    output = tmp_path / "report.xml"

    convert_report(source, output, routing)

    root = ET.parse(output).getroot()
    assert root.get("tests") == str(1 + has_execution)
    assert root.get("skipped") == "1"
    cases = {case.get("name"): case for case in root.findall("testsuite/testcase")}
    assert cases["Routed"].get("status") == "notrun"
    assert "trusted matching Snapshot" in cases["Routed"].find("skipped").get("message")
    assert "Unobserved" not in cases


@pytest.mark.parametrize("bad", ["{", '{"errors":1,"testsuites":[]}', '{"testsuites":[null]}'])
def test_malformed_input_removes_stale_xml_and_does_not_publish_pass(tmp_path, bad):
    source = tmp_path / "gtest.json"
    source.write_text(bad)
    output = tmp_path / "report.xml"
    output.write_text("<testsuites tests='123'/>")

    with pytest.raises(ValueError):
        convert_report(source, output)

    assert not output.exists()
    assert source.read_text() == bad


def test_missing_results_remove_stale_xml_without_an_empty_pass_report(tmp_path):
    output = tmp_path / "report.xml"
    output.write_text("old report")
    convert_report(tmp_path / "missing.json", output)
    assert not output.exists()
