# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import importlib.util
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "collect_routing_target.py"
SPEC = importlib.util.spec_from_file_location("routing_target", SCRIPT)
COLLECTOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COLLECTOR)
REPORTS = [f"provider.shard{index}.results.xml" for index in range(2)]
ACCURACY_SUITE = "QnnAcc_Clip_AccuracyTest"


def gtest_report(suite, *cases):
    return (
        f'<testsuites name="AllTests" tests="{len(cases)}">'
        f'<testsuite name="{suite}" tests="{len(cases)}">{"".join(cases)}</testsuite></testsuites>'
    )


def passing_case(name):
    return f'<testcase name="{name}" status="run" result="completed" />'


def test_collect_build_uses_git_bash_on_windows_without_path_lookup(tmp_path, monkeypatch):
    program_files = tmp_path / "Program Files"
    monkeypatch.setenv("PROGRAMW6432", str(program_files))
    monkeypatch.setattr(COLLECTOR, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(COLLECTOR, "identity", lambda: {"run_id": "42"})
    bin_dir = tmp_path / "build" / "Release" / "Release"

    def resolve(args, **kwargs):
        assert Path(args[0]) == program_files / "Git" / "bin" / "bash.exe"
        assert args[1:] == [
            SCRIPT.with_name("resolve_tool_versions.sh").as_posix(),
            f"--bin-dir={bin_dir.as_posix()}",
            "both",
        ]
        return SimpleNamespace(stdout="qairt=2.52.0\nort=1.30.0\n")

    monkeypatch.setattr(COLLECTOR.subprocess, "run", resolve)
    assert COLLECTOR.collect_build(bin_dir) == {
        "schema_version": 1,
        "identity": {"run_id": "42"},
        "qairt_version": "2.52.0",
        "ort_version": "1.30.0",
    }


@pytest.mark.parametrize(
    ("build_context", "expected_build"),
    [('{"schema_version": 1}', {"schema_version": 1}), (None, {}), ("null", {}), ("broken", {})],
)
def test_fresh_shard_reports_and_architecture_are_collected(tmp_path, build_context, expected_build):
    context = tmp_path / "build.json"
    if build_context is not None:
        context.write_text(build_context)
    started = tmp_path / "started.txt"
    started.write_text(str(time.time() - 5))
    for index in range(2):
        (tmp_path / REPORTS[index]).write_text(gtest_report(ACCURACY_SUITE, passing_case(f"Case{index}")))
    (tmp_path / "LastTest.log").write_text("QNN platform attributes: HTP arch: 73, SDK version: 2.52")
    result = COLLECTOR.collect_evidence(context, tmp_path, started, REPORTS)
    assert result["target_htp_arch"] == 73
    assert result["build"] == expected_build
    assert result["errors"] == []
    assert result["evidence_complete"] is True
    assert len(result["accuracy_outcomes"]) == 2


def test_stale_reports_and_logs_cannot_supply_target_evidence(tmp_path):
    context = tmp_path / "build.json"
    context.write_text("{}")
    started = tmp_path / "started.txt"
    started.write_text(str(time.time()))
    for path, content in (
        (
            tmp_path / "stale.results.xml",
            gtest_report(ACCURACY_SUITE, passing_case("Case")),
        ),
        (tmp_path / "LastTest.log", "HTP arch: 73"),
    ):
        path.write_text(content)
        os.utime(path, (1, 1))
    result = COLLECTOR.collect_evidence(context, tmp_path, started, ["stale.results.xml"])
    assert not result["accuracy_outcomes"]
    assert result["target_htp_arch"] is None
    assert result["errors"]
    assert result["evidence_complete"] is False


@pytest.mark.parametrize("report", ["malformed", "duplicate", "skipped", "failed"])
def test_bad_or_nonpassing_reports_do_not_supply_pass_evidence(tmp_path, report):
    context = tmp_path / "build.json"
    context.write_text("{}")
    started = tmp_path / "started.txt"
    started.write_text(str(time.time() - 5))
    cases = [passing_case("Case")]
    if report == "skipped":
        cases = ['<testcase name="Case" status="run" result="skipped"><skipped /></testcase>']
    elif report == "failed":
        cases = ['<testcase name="Case" status="run" result="completed"><failure /></testcase>']
    elif report == "duplicate":
        cases *= 2
    xml = gtest_report(ACCURACY_SUITE, *cases)
    (tmp_path / "provider.results.xml").write_text("broken" if report == "malformed" else xml)
    (tmp_path / "LastTest.log").write_text("HTP arch: 73")
    result = COLLECTOR.collect_evidence(context, tmp_path, started, ["provider.results.xml"])
    if report in ("malformed", "duplicate"):
        assert result["errors"]
    else:
        assert result["evidence_complete"] is True
        assert result["accuracy_outcomes"]["QnnAcc_Clip_AccuracyTest.Case"] == "not_passed"


@pytest.mark.parametrize(
    "other_report", ["missing", "stale", "malformed", "ambiguous", "wrong_root", "empty", "suite_count", "root_count"]
)
def test_incomplete_shards_keep_observed_cases(tmp_path, other_report):
    context = tmp_path / "build.json"
    context.write_text("{}")
    started = tmp_path / "started.txt"
    started.write_text(str(time.time() - 5))
    xml = gtest_report(ACCURACY_SUITE, passing_case("Case0"))
    (tmp_path / REPORTS[0]).write_text(xml)
    if other_report != "missing":
        other = tmp_path / REPORTS[1]
        other_xml = gtest_report(ACCURACY_SUITE, passing_case("Case1"))
        if other_report == "malformed":
            other_xml = "broken"
        elif other_report == "wrong_root":
            other_xml = "<error/>"
        elif other_report == "empty":
            other_xml = '<testsuites name="AllTests" tests="0"/>'
        elif other_report == "suite_count":
            other_xml = other_xml.replace(f'name="{ACCURACY_SUITE}" tests="1"', f'name="{ACCURACY_SUITE}" tests="3"')
        elif other_report == "root_count":
            other_xml = other_xml.replace('name="AllTests" tests="1"', 'name="AllTests" tests="3"')
        other.write_text(other_xml)
        if other_report == "stale":
            os.utime(other, (1, 1))
        elif other_report == "ambiguous":
            nested = tmp_path / "nested"
            nested.mkdir()
            (nested / REPORTS[1]).write_text(other_xml)
    # An unrelated report cannot replace the missing provider shard.
    (tmp_path / "other.results.xml").write_text(xml)
    (tmp_path / "LastTest.log").write_text("HTP arch: 73")

    result = COLLECTOR.collect_evidence(context, tmp_path, started, REPORTS)

    assert result["accuracy_outcomes"] == {"QnnAcc_Clip_AccuracyTest.Case0": "passed"}
    assert result["target_htp_arch"] == 73
    assert result["evidence_complete"] is False
    assert any(REPORTS[1] in error for error in result["errors"])


def test_shard_without_accuracy_and_gtest_ad_hoc_failures_keep_real_outcomes(tmp_path):
    # GTest does not count synthetic suite/environment failures as registered tests.
    synthetic = '<testcase name="" classname="" status="run" result="completed"><failure /></testcase>'
    (tmp_path / REPORTS[0]).write_text(
        gtest_report(ACCURACY_SUITE, passing_case("Case0")).replace("</testsuite>", synthetic + "</testsuite>")
    )
    (tmp_path / REPORTS[1]).write_text(
        gtest_report("QnnUnit_ExampleTest", passing_case("Case")).replace(
            "</testsuites>",
            '<testsuite name="NonTestSuiteFailure" tests="1">' + synthetic + "</testsuite></testsuites>",
        )
    )
    (tmp_path / "LastTest.log").write_text("HTP arch: 73")
    started = tmp_path / "started.txt"
    started.write_text(str(time.time() - 5))

    result = COLLECTOR.collect_evidence(tmp_path / "build.json", tmp_path, started, REPORTS)

    assert result["evidence_complete"] is True
    assert result["accuracy_outcomes"] == {f"{ACCURACY_SUITE}.Case0": "passed"}


def test_missing_expected_report_set_is_incomplete(tmp_path):
    context = tmp_path / "build.json"
    context.write_text("{}")
    started = tmp_path / "started.txt"
    started.write_text(str(time.time() - 5))
    result = COLLECTOR.collect_evidence(context, tmp_path, started, [])
    assert result["evidence_complete"] is False
    assert "Expected provider reports are missing" in result["errors"]


def test_collect_build_uses_actual_shared_resolver(tmp_path):
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    (sdk / "sdk.yaml").write_text("version: 2.52.0\n")
    ort = tmp_path / "ort"
    ort.mkdir()
    (ort / "VERSION_NUMBER").write_text("1.30.0\n")
    (tmp_path / "CMakeCache.txt").write_text(
        f"onnxruntime_QNN_HOME:PATH={sdk.as_posix()}\nonnxruntime_ORT_HOME:PATH={ort.as_posix()}\n"
    )
    result = COLLECTOR.collect_build(tmp_path)
    assert result["qairt_version"] == "2.52.0"
    assert result["ort_version"] == "1.30.0"
