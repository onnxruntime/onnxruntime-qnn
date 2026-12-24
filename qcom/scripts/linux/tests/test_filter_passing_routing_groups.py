# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Tests for selecting accuracy-verified QNN EP golden groups."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "filter_passing_routing_groups.py"
SPEC = importlib.util.spec_from_file_location("filter_passing_routing_groups", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def suite(name, *cases):
    return {"name": name, "testsuite": list(cases)}


def completed_case(**overrides):
    case = {"result": "COMPLETED", "status": "RUN", "failures": []}
    case.update(overrides)
    return case


@pytest.mark.parametrize(
    "testsuites, expected",
    [
        (
            [suite("QnnAcc_Clip_AccuracyTest", completed_case())],
            ["Clip"],
        ),
        (
            [suite("QnnAcc_Conv_AccuracyTest", completed_case(failures=[{}]))],
            [],
        ),
        (
            [suite("QnnAcc_Gelu_AccuracyTest", completed_case(result="SKIPPED"))],
            [],
        ),
        (
            [suite("QnnAcc_Gelu_AccuracyTest", completed_case(status="NOTRUN"))],
            [],
        ),
        (
            [
                suite("QnnAcc_Resize_AccuracyTest", completed_case()),
                suite("QnnAcc_Resize_Accuracy_Fp16Test", completed_case(failures=[{}])),
                suite("UnrelatedSuite", completed_case()),
            ],
            [],
        ),
        (
            [
                suite("QnnAcc_Clip_AccuracyTest", completed_case()),
                suite("UnrelatedSuite", completed_case(failures=[{}])),
            ],
            ["Clip"],
        ),
    ],
    ids=["passing", "failure", "skipped", "notrun", "mixed_variants", "unrelated_suite"],
)
def test_filter_pass_groups(testsuites, expected):
    assert MODULE.filter_pass_groups({"testsuites": testsuites}) == expected


@pytest.mark.parametrize("failure", [False, True])
def test_integration_only_group_can_supply_passing_publication_evidence(failure):
    report = {
        "testsuites": [
            suite("Cases/QnnInteg_Foo_Bar_Integration_HTP_U8Test", completed_case(failures=[{}] if failure else []))
        ]
    }
    assert MODULE.filter_pass_groups(report) == ([] if failure else ["Foo_Bar"])


@pytest.mark.parametrize(
    "case", [completed_case(failures=[{}]), completed_case(result="SKIPPED"), completed_case(status="NOTRUN")]
)
def test_paired_integration_failure_blocks_passing_accuracy_group(case):
    report = {
        "testsuites": [suite("QnnAcc_Foo_AccuracyTest", completed_case()), suite("QnnInteg_Foo_IntegrationTest", case)]
    }
    assert MODULE.filter_pass_groups(report) == []


def test_general_integration_is_not_publication_evidence():
    report = {
        "testsuites": [
            suite("QnnAcc_Foo_AccuracyTest", completed_case()),
            suite("QnnInteg_OrtApiTest", completed_case(failures=[{}])),
        ]
    }
    assert MODULE.filter_pass_groups(report) == ["Foo"]


def test_ambiguous_accuracy_blocks_its_possible_integration_group():
    report = {
        "testsuites": [
            suite("QnnInteg_Foo_Integration_HTP_Accuracy_QDQTest", completed_case()),
            suite("QnnAcc_Foo_Accuracy_HTP_Accuracy_QDQTest", completed_case()),
        ]
    }
    assert MODULE.filter_pass_groups(report) == []


@pytest.mark.parametrize(
    "input_text,expected",
    [
        (json.dumps({"testsuites": [suite("QnnInteg_Foo_IntegrationTest", completed_case())]}), 0),
        (json.dumps({"testsuites": [suite("QnnInteg_Foo_IntegrationTest", completed_case(status="NOTRUN"))]}), 1),
        ("{", 2),
    ],
)
def test_legacy_passing_group_entry_preserves_stdout_and_exit_code(tmp_path, input_text, expected):
    source = tmp_path / "targets.json"
    source.write_text(input_text)
    results = []
    for script in (SCRIPT, SCRIPT.with_name("filter_accuracy_pass_groups.py")):
        result = subprocess.run(
            [sys.executable, str(script), str(source)], cwd=tmp_path, capture_output=True, text=True, check=False
        )
        assert result.returncode == expected, result.stderr
        results.append(result.stdout)
    assert results[0] == results[1]
