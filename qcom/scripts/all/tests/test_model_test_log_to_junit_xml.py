# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import logging
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from model_test_log_to_junit_xml import main, parse


@pytest.mark.parametrize("system,encoding", [("Linux", "utf-8"), ("Windows", "utf-16")])
def test_zero_model_summary_produces_empty_xml_with_warning(tmp_path, capsys, caplog, system, encoding):
    log = tmp_path / "context-cache.log"
    log.write_text(
        "Skip test case:: model in testdata/model as it has training domain\n"
        "result:\n\tModels: 0\n\tTotal test cases: 0\n\t\tSucceeded: 0\n\t\tFailed: 0\n",
        encoding=encoding,
    )
    with (
        patch("model_test_log_to_junit_xml.platform.uname", return_value=SimpleNamespace(system=system)),
        caplog.at_level(logging.WARNING),
    ):
        main(log)
    xml = ET.fromstring(capsys.readouterr().out)
    assert xml.tag == "testsuites"
    assert xml.attrib["tests"] == "0"
    assert list(xml) == []
    assert "No models were executed" in caplog.text


def test_empty_suite_does_not_hide_a_model_failure(tmp_path: Path):
    log = tmp_path / "models.log"
    log.write_text(
        "result:\n\tModels: 0\n\tTotal test cases: 0\n"
        "Load Test Case: model in testdata/qdq/model\n"
        "test model failed, please fix it\n"
        "result:\n\tModels: 1\n\tTotal test cases: 1\n",
        encoding="utf-8",
    )
    suites = parse(log)
    assert len(suites) == 1
    assert suites[0].is_failure
    xml = suites[0].to_xml()
    assert xml.attrib["failures"] == "1"
    assert xml.find("testcase/failure") is not None


def test_loaded_model_result_still_passes(tmp_path: Path):
    log = tmp_path / "models.log"
    log.write_text("Load Test Case: model in testdata/qdq/model\nresult:\n", encoding="utf-8")
    suites = parse(log)
    assert len(suites) == 1
    assert list(suites[0].cases) == ["model"]
    assert not suites[0].is_failure


@pytest.mark.parametrize(
    "contents",
    [
        "",
        "QNN is not supported in this build\n",
        "Load Test Case: model in testdata/model\n",
        "result:\n",
        "result:\n\tModels: 1\n\tTotal test cases: 1\n",
        "result:\n\tModels: 0\n\tTotal test cases: 1\n",
    ],
)
def test_missing_or_inconsistent_results_are_rejected(tmp_path: Path, contents: str):
    log = tmp_path / "invalid.log"
    log.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError):
        parse(log)
