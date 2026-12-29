# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Target routing stays observe-only and fails safe on incompatible evidence."""

import ast
import copy
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from export_accuracy_routing import routing_payload_sha256

SCRIPT = Path(__file__).resolve().parents[1] / "consume_accuracy_routing.py"
SPEC = importlib.util.spec_from_file_location("routing_consumer", SCRIPT)
CONSUMER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CONSUMER)
CASE = "QnnAcc_Clip_AccuracyTest.Case"
SNAPSHOT = "QnnSnapshot_Clip_OpBuilderTest.Case"
IDENTITY = {
    "source_commit_sha": "a" * 40,
    "workflow_sha": "a" * 40,
    "repository": "owner/repo",
    "workflow_ref": "owner/repo/workflow@refs/pull/1/merge",
    "run_id": "10",
    "run_attempt": "1",
}


def sign(artifact):
    artifact["payload_sha256"] = routing_payload_sha256(artifact)


@pytest.fixture
def inputs():
    artifact = {
        "evidence_granularity": "testcase",
        "decision_granularity": "testcase",
        "producer": {
            **IDENTITY,
            "job": "test",
            "qairt_version": "2.52",
            "ort_version": "1.30",
            "golden_profile": "linux-simulator",
            "target_htp_arch": 73,
        },
        "golden_manifest": {"qairt_version": "2.52", "ort_version": "1.30", "golden_profile": "linux-simulator"},
        "versions_match": True,
        "mode": "compare",
        "selection_complete": True,
        "runner_exit_code": 0,
        "snapshots": [{"test_id": SNAPSHOT, "status": "match"}],
        "accuracy_decisions": [
            {"accuracy_test_id": CASE, "snapshot_test_ids": [SNAPSHOT], "status": "match", "runner_action": "skip"}
        ],
    }
    target = {
        "schema_version": 1,
        "identity": IDENTITY,
        "build": {"schema_version": 1, "identity": IDENTITY, "qairt_version": "2.52", "ort_version": "1.30"},
        "target_platform": "windows-arm64",
        "target_htp_arch": 73,
        "accuracy_outcomes": {CASE: "passed"},
        "evidence_complete": True,
        "errors": [],
    }
    policy = {
        "schema_version": 1,
        "default": "unresolved",
        "target_platform": "windows-arm64",
        "target_htp_arch": 73,
        "producer_golden_profile": "linux-simulator",
        "cases": {
            CASE: {
                "responsibility": "simulator_gated_common",
                "reviewed": True,
                "equivalence_evidence": "reviewed-evidence",
                "snapshot_test_ids": [SNAPSHOT],
            }
        },
    }
    sign(artifact)
    return artifact, target, policy


def test_match_proposes_skip_without_changing_execution(inputs):
    assert "schema_version" not in inputs[0]
    result = CONSUMER.select_shadow(*inputs, IDENTITY)
    assert result["would_skip"] == 1
    assert not result["target_execution_changed"]
    assert result["false_skip_candidates"] == 0


@pytest.mark.parametrize(
    ("granularity", "reason"),
    [("operator_group", "invalid_artifact_contract"), ("none", "no_routing_decision")],
)
def test_non_testcase_decisions_do_not_authorize_skips(inputs, granularity, reason):
    artifact, target, policy = inputs
    artifact["decision_granularity"] = granularity
    sign(artifact)

    result = CONSUMER.select_shadow(artifact, target, policy, IDENTITY)

    assert reason in result["fallback_reasons"]
    assert result["would_skip"] == 0
    assert result["would_run"] == 1
    assert result["cases"][0]["actual_outcome"] == "passed"


def test_provider_observation_never_authorizes_skip(inputs):
    artifact, target, policy = inputs
    artifact.update(mode="provider_observation", decision_granularity="none", selection_complete=False)
    sign(artifact)

    result = CONSUMER.select_shadow(artifact, target, policy, IDENTITY)

    assert result["would_skip"] == 0
    assert result["would_run"] == 1
    assert "provider_observation_does_not_authorize_skips" in result["fallback_reasons"]
    assert "invalid_artifact_contract" not in result["fallback_reasons"]


def test_actual_testcase_routing_contract_is_consumed(inputs, tmp_path):
    repo = SCRIPT.parents[3]
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    expected = IDENTITY | {"source_commit_sha": source, "workflow_sha": source}
    snapshot_list = tmp_path / "snapshot-list.txt"
    accuracy_list = tmp_path / "accuracy-list.txt"
    snapshot_list.write_text("QnnSnapshot_Clip_OpBuilderTest.\n  Case\n")
    accuracy_list.write_text("QnnAcc_Clip_AccuracyTest.\n  Case\n")
    report = tmp_path / "snapshot.json"
    report.write_text(
        json.dumps(
            {
                "testsuites": [
                    {
                        "name": "QnnSnapshot_Clip_OpBuilderTest",
                        "testsuite": [{"name": "Case", "status": "RUN", "result": "COMPLETED"}],
                    }
                ]
            }
        )
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"qairt_version": "2.52.0", "ort_version": "1.30.0", "golden_profile": "linux-simulator"})
    )
    env = os.environ | {
        "GITHUB_SHA": source,
        "GITHUB_REPOSITORY": expected["repository"],
        "GITHUB_WORKFLOW_REF": expected["workflow_ref"],
        "GITHUB_RUN_ID": expected["run_id"],
        "GITHUB_RUN_ATTEMPT": expected["run_attempt"],
        "GITHUB_JOB": "test",
    }
    output = tmp_path / "routing.json"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT.with_name("export_accuracy_routing.py")),
            f"--snapshot-json={report}",
            f"--snapshot-list={snapshot_list}",
            f"--accuracy-list={accuracy_list}",
            f"--manifest={manifest}",
            f"--source-commit={source}",
            "--qairt-version=2.52.0",
            "--ort-version=1.30.0",
            "--mode=compare",
            "--selection-complete",
            "--runner-exit=0",
            "--snapshot-exit=0",
            f"--output={output}",
        ],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    artifact = json.loads(output.read_text())
    _, target, policy = inputs
    target["identity"] = expected
    target["build"].update(identity=expected, qairt_version="2.52.0", ort_version="1.30.0")
    result = CONSUMER.select_shadow(artifact, target, policy, expected)
    assert artifact["decision_granularity"] == "testcase"
    assert artifact["accuracy_decisions"][0]["runner_action"] == "skip"
    assert result["would_skip"] == 0
    assert result["would_run"] == 1
    # Linux routing does not establish the target HTP architecture.
    assert "producer_profile_mismatch" in result["fallback_reasons"]
    assert "artifact_integrity_failure" not in result["fallback_reasons"]
    assert "invalid_artifact_contract" not in result["fallback_reasons"]
    assert "unexpected_producer_job" not in result["fallback_reasons"]
    assert not any("identity_mismatch" in reason for reason in result["fallback_reasons"])


def test_shadow_workflow_uses_existing_jobs_and_active_producer_artifact():
    repo = SCRIPT.parents[3]
    workflow = yaml.safe_load((repo / ".github/workflows/qualcomm-internal-build-and-test.yml").read_text())
    jobs = workflow["jobs"]
    shadow = jobs["windows-arm64-v73-routing-shadow"]
    assert all(name in jobs for name in shadow["needs"])
    assert "build-and-test-linux-x86_64-ubuntu-22-04" in shadow["needs"]
    linux = next(step for step in shadow["steps"] if step.get("name") == "Download Linux routing result")
    single_os = yaml.safe_load((repo / ".github/workflows/qualcomm-internal-build-and-test-single-os.yml").read_text())
    producer = next(
        step
        for step in single_os["jobs"]["test"]["steps"]
        if step.get("name") == "Upload Linux snapshot routing result"
    )
    name = producer["with"]["name"].replace("${{ inputs.target_os }}", "linux")
    name = name.replace("${{ inputs.target_arch }}", "x86_64_ubuntu_22_04")
    name = name.replace("${{ inputs.build_config }}", "Release")
    assert linux["with"]["name"] == name
    windows = jobs["build-and-test-windows-arm64"]["with"]
    assert windows["qnn_internal_test_symbols"] is True
    assert windows["run_tests"] is True
    assert windows["build_test_same_runner"] is False


def test_shadow_preserves_the_manual_dispatch_input_limit_and_required_zip():
    repo = SCRIPT.parents[3]
    single_os = yaml.load(
        (repo / ".github/workflows/qualcomm-internal-build-and-test-single-os.yml").read_text(), Loader=yaml.BaseLoader
    )
    assert len(single_os["on"]["workflow_dispatch"]["inputs"]) <= 25
    jobs = single_os["jobs"]
    build_steps = jobs["build"]["steps"]
    test_steps = jobs["test"]["steps"]
    upload = next(step for step in build_steps if step.get("name") == "Upload Windows ARM64 routing build context")
    download = next(step for step in test_steps if step.get("name") == "Download Windows ARM64 routing build context")
    assert upload["with"]["name"] == download["with"]["name"]
    assert upload["continue-on-error"] == download["continue-on-error"] == "true"
    assert any(step.get("uses") == "./.github/actions/internal-symbol-test-inputs" for step in build_steps)
    archive_download = next(
        step for step in test_steps if step.get("name") == "Download Windows internal-symbol test inputs"
    )
    assert archive_download["with"]["name"] != download["with"]["name"]
    assert "continue-on-error" not in archive_download
    action = yaml.safe_load((repo / ".github/actions/internal-symbol-test-inputs/action.yml").read_text())
    archive = next(step for step in action["runs"]["steps"] if step["name"] == "Upload internal-symbol test inputs")
    assert archive["with"]["if-no-files-found"] == "error"
    assert len(archive["with"]["path"].splitlines()) == 1


def _render_artifact_name(template, inputs):
    """Evaluate the literal/inputs comparisons used by artifact-name expressions."""

    def value(term):
        term = term.strip()
        comparison = re.fullmatch(r"inputs\.(\w+)\s*(==|!=)\s*'([^']*)'", term)
        if comparison:
            key, operator, expected = comparison.groups()
            equal = inputs[key] == expected
            return equal if operator == "==" else not equal
        if term.startswith("inputs."):
            return inputs[term.removeprefix("inputs.")]
        return ast.literal_eval(term)

    def expression(match):
        for alternative in match.group(1).split("||"):
            result = True
            for term in alternative.split("&&"):
                if result:
                    result = value(term)
            if result:
                break
        return str(result)

    return re.sub(r"\$\{\{(.*?)\}\}", expression, template)


@pytest.mark.parametrize("runner_arch", ["ARM64", "X64"])
@pytest.mark.parametrize("python_version", ["3.12", "None"])
def test_shadow_windows_artifact_name_matches_producer(runner_arch, python_version):
    repo = SCRIPT.parents[3]
    workflow = yaml.safe_load((repo / ".github/workflows/qualcomm-internal-build-and-test.yml").read_text())
    single_os = yaml.safe_load((repo / ".github/workflows/qualcomm-internal-build-and-test-single-os.yml").read_text())
    inputs = {"windows_arm64_runner_arch": runner_arch, "target_py_vsn": python_version}
    windows = workflow["jobs"]["build-and-test-windows-arm64"]["with"]
    target_python = _render_artifact_name(windows["target_py_vsn"], inputs)
    producer = next(step for step in single_os["jobs"]["test"]["steps"] if step.get("name") == "Upload Test Results")
    target_inputs = {
        "target_os": "windows",
        "target_arch": "arm64",
        "qnn_internal_test_symbols": True,
        "target_py_vsn": target_python,
    }
    produced_name = _render_artifact_name(producer["with"]["name"], target_inputs)
    downloader = next(
        step
        for step in workflow["jobs"]["windows-arm64-v73-routing-shadow"]["steps"]
        if step.get("name") == "Download Windows ARM64 target evidence"
    )
    assert _render_artifact_name(downloader["with"]["name"], inputs) == produced_name


@pytest.mark.parametrize(
    "change",
    [
        "commit",
        "attempt",
        "workflow",
        "integrity",
        "contract",
        "workflow_sha",
        "profile",
        "architecture",
        "qairt",
        "ort",
        "force",
        "incomplete",
        "producer_failure",
        "producer_job",
        "build_identity",
        "missing_build",
        "target_arch",
        "drift",
        "missing_snapshot",
        "missing_mapping",
        "unresolved",
        "always_run",
        "unreviewed",
    ],
)
def test_uncertainty_proposes_run(inputs, change):
    artifact, target, policy = copy.deepcopy(inputs)
    if change in ("commit", "attempt", "workflow"):
        key = {"commit": "source_commit_sha", "attempt": "run_attempt", "workflow": "workflow_ref"}[change]
        artifact["producer"][key] = "other"
    elif change == "contract":
        artifact["evidence_granularity"] = "unknown"
    elif change == "workflow_sha":
        artifact["producer"]["workflow_sha"] = "other"
    elif change == "profile":
        artifact["producer"]["golden_profile"] = "other"
    elif change == "architecture":
        artifact["producer"]["target_htp_arch"] = None
    elif change in ("qairt", "ort"):
        target["build"][change + "_version"] = "other"
    elif change == "force":
        artifact["mode"] = "force_accuracy"
    elif change == "incomplete":
        artifact["selection_complete"] = False
    elif change == "producer_failure":
        artifact["runner_exit_code"] = 1
    elif change == "producer_job":
        artifact["producer"]["job"] = "build"
    elif change == "build_identity":
        target["build"]["identity"] = {**IDENTITY, "source_commit_sha": "other"}
    elif change == "missing_build":
        target["build"] = {}
    elif change == "target_arch":
        target["target_htp_arch"] = 81
    elif change == "drift":
        artifact["accuracy_decisions"][0]["status"] = "drift"
    elif change == "missing_snapshot":
        artifact["snapshots"] = []
    elif change == "missing_mapping":
        policy["cases"] = {}
    elif change == "unresolved":
        policy["cases"][CASE]["responsibility"] = "unresolved"
    elif change == "always_run":
        policy["cases"][CASE]["responsibility"] = "always_run_platform_specific"
    elif change == "unreviewed":
        policy["cases"][CASE]["reviewed"] = False
    if change != "integrity":
        sign(artifact)
    else:
        artifact["note"] = "Added after the producer calculated the digest"
    result = CONSUMER.select_shadow(artifact, target, policy, IDENTITY)
    if change == "integrity":
        assert "artifact_integrity_failure" in result["fallback_reasons"]
    elif change == "producer_job":
        assert "unexpected_producer_job" in result["fallback_reasons"]
    elif change == "missing_build":
        assert "target_build_identity_mismatch" in result["fallback_reasons"]
        assert result["cases"][0]["actual_outcome"] == "passed"
    assert result["would_skip"] == 0
    assert result["would_run"] == 1
    assert not result["target_execution_changed"]


@pytest.mark.parametrize("field", ["run_attempt", "run_id", "source_commit_sha"])
def test_stale_target_outcomes_are_not_reported(inputs, field):
    artifact, target, policy = inputs
    target["identity"] = {**IDENTITY, field: "previous"}

    result = CONSUMER.select_shadow(artifact, target, policy, IDENTITY)

    assert "target_identity_mismatch" in result["fallback_reasons"]
    assert not result["target_evidence_complete"]
    assert result["cases"] == []
    assert all(result[key] is None for key in ("would_skip", "would_run", "false_skip_candidates"))
    assert not result["target_execution_changed"]


@pytest.mark.parametrize(
    ("source_change", "reason"),
    [
        (None, "invalid_artifact_contract"),
        ({"snapshots": None}, "invalid_artifact_contract"),
        ({"producer": None}, "invalid_artifact_contract"),
        ({"accuracy_decisions": [None]}, "invalid_artifact_contract"),
        ({"versions_match": False}, "untrusted_golden_manifest"),
    ],
)
def test_current_target_outcomes_survive_unusable_linux_evidence(inputs, source_change, reason):
    artifact, target, policy = inputs
    artifact = {} if source_change is None else artifact | source_change
    sign(artifact)
    target["accuracy_outcomes"][CASE] = "not_passed"

    result = CONSUMER.select_shadow(artifact, target, policy, IDENTITY)

    assert reason in result["fallback_reasons"]
    assert result["target_evidence_complete"]
    assert result["cases"][0]["accuracy_test_id"] == CASE
    assert result["cases"][0]["actual_outcome"] == "not_passed"
    assert result["cases"][0]["proposed_action"] == "run"
    assert result["would_run"] == 1
    assert result["would_skip"] == 0
    assert result["false_skip_candidates"] == 0


def test_failed_target_outcome_is_a_false_skip_candidate(inputs):
    artifact, target, policy = inputs
    target["accuracy_outcomes"][CASE] = "not_passed"
    result = CONSUMER.select_shadow(artifact, target, policy, IDENTITY)
    assert result["false_skip_candidates"] == 1


@pytest.mark.parametrize("completeness", [False, None, True])
def test_incomplete_target_keeps_rows_but_totals_are_unknown(inputs, completeness):
    artifact, target, policy = inputs
    if completeness is None:
        target.pop("evidence_complete")
    else:
        target["evidence_complete"] = completeness
    # Errors must override an otherwise complete marker.
    if completeness is True:
        target["errors"] = ["Expected provider report is missing: shard1"]
    result = CONSUMER.select_shadow(artifact, target, policy, IDENTITY)
    assert result["target_evidence_complete"] is False
    assert "target_evidence_incomplete" in result["fallback_reasons"]
    assert result["target_evidence_errors"] == target["errors"]
    assert result["cases"][0]["accuracy_test_id"] == CASE
    assert result["cases"][0]["actual_outcome"] == "passed"
    assert result["cases"][0]["proposed_action"] == "run"
    assert all(result[key] is None for key in ("would_skip", "would_run", "false_skip_candidates"))
    assert not result["target_execution_changed"]


def test_workflow_declares_both_expected_provider_shards():
    repo = SCRIPT.parents[3]
    workflow = yaml.safe_load((repo / ".github/workflows/qualcomm-internal-build-and-test-single-os.yml").read_text())
    collector = next(
        step
        for step in workflow["jobs"]["test"]["steps"]
        if step.get("name") == "Collect Windows ARM64 routing observation evidence"
    )
    for index in range(2):
        assert (
            f'--expected-report="onnxruntime_provider_test.exe.${{{{ inputs.build_config }}}}.shard{index}.results.xml"'
            in collector["run"]
        )


@pytest.mark.parametrize("data", [None, "not-json", "[]", '{"snapshots":null}'])
def test_cli_missing_or_malformed_input_emits_fallback_report(tmp_path, data):
    artifact = tmp_path / "artifact.json"
    if data is not None:
        artifact.write_text(data)
    target = tmp_path / "target.json"
    policy = tmp_path / "policy.json"
    target.write_text("{}")
    policy.write_text("{}")
    output = tmp_path / "observation.json"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            f"--artifact={artifact}",
            f"--target-evidence={target}",
            f"--policy={policy}",
            f"--output={output}",
            "--source-commit=" + "a" * 40,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(output.read_text())
    assert all(report[key] is None for key in ("would_skip", "would_run", "false_skip_candidates"))
    assert "would skip=unknown" in result.stdout


@pytest.mark.parametrize("complete", [True, False])
def test_cli_valid_artifact_and_unresolved_policy(inputs, tmp_path, complete):
    artifact, target, policy = inputs
    policy["cases"] = {}
    if not complete:
        target["evidence_complete"] = False
        target["errors"] = ["Expected provider report is missing: shard1"]
    for name, value in (("artifact", artifact), ("target", target), ("policy", policy)):
        (tmp_path / f"{name}.json").write_text(json.dumps(value))
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            f"--artifact={tmp_path / 'artifact.json'}",
            f"--target-evidence={tmp_path / 'target.json'}",
            f"--policy={tmp_path / 'policy.json'}",
            f"--output={tmp_path / 'observation.json'}",
            "--source-commit=" + IDENTITY["source_commit_sha"],
        ],
        env=os.environ
        | {
            "GITHUB_REPOSITORY": IDENTITY["repository"],
            "GITHUB_WORKFLOW_REF": IDENTITY["workflow_ref"],
            "GITHUB_SHA": IDENTITY["workflow_sha"],
            "GITHUB_RUN_ID": "10",
            "GITHUB_RUN_ATTEMPT": "1",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads((tmp_path / "observation.json").read_text())
    if complete:
        assert report["would_run"] == 1
    else:
        assert all(report[key] is None for key in ("would_skip", "would_run", "false_skip_candidates"))
        assert "would skip=unknown, would run=unknown, false-skip candidates=unknown" in result.stdout
        assert "target_evidence_incomplete" in result.stdout
        assert report["cases"][0]["actual_outcome"] == "passed"
    assert "unresolved_responsibility" in report["cases"][0]["reasons"]
