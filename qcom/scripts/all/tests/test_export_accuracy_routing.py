# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Regression tests for exporting observed selection without changing routing."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

SCRIPT = Path(__file__).resolve().parents[1] / "export_accuracy_routing.py"
RUNNER = SCRIPT.with_name("run_snapshot_accuracy.sh")
SNAPSHOT = "QnnSnapshot_Clip_OpBuilderTest"
ACCURACY = "QnnAcc_Clip_AccuracyTest"


def export(tmp_path, snapshot, manifest, extra=(), snapshot_list=None, accuracy_list=None):
    (tmp_path / "snapshots.txt").write_text(snapshot_list or f"{SNAPSHOT}.\n  Case\n")
    (tmp_path / "accuracy.txt").write_text(
        accuracy_list or f"{ACCURACY}.\n  Case\nQnnAcc_Other_AccuracyTest.\n  Other\n"
    )
    (tmp_path / "snapshot.json").write_text(json.dumps(snapshot))
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            f"--snapshot-json={tmp_path / 'snapshot.json'}",
            f"--snapshot-list={tmp_path / 'snapshots.txt'}",
            f"--accuracy-list={tmp_path / 'accuracy.txt'}",
            f"--manifest={tmp_path / 'manifest.json'}",
            f"--output={tmp_path / 'result.json'}",
            "--source-commit=" + "a" * 40,
            "--qairt-version=2.52",
            "--ort-version=1.30",
            "--mode=compare",
            "--runner-exit=0",
            "--snapshot-exit=0",
            *extra,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads((tmp_path / "result.json").read_text())


def snapshot(case):
    return {"testsuites": [{"name": SNAPSHOT, "testsuite": [{"name": "Case", **case}]}]}


MANIFEST = {"qairt_version": "2.52", "ort_version": "1.30", "golden_profile": "linux-x86_64-htp-simulator"}
PASS = {"status": "RUN", "result": "COMPLETED"}


@pytest.mark.parametrize(
    "case, manifest, targets, expected",
    [
        (PASS, MANIFEST, "", "match"),
        ({**PASS, "failures": [{"failure": "[QNN_SNAPSHOT_DRIFT]"}]}, MANIFEST, "Clip", "drift"),
        ({**PASS, "failures": [{"failure": "[QNN_GOLDEN_ABSENT]"}]}, MANIFEST, "Clip", "untrusted"),
        ({"status": "RUN", "result": "SKIPPED"}, MANIFEST, "Clip", "untrusted"),
        (PASS, {}, "", "untrusted"),
        (PASS, {**MANIFEST, "qairt_version": "different"}, "", "untrusted"),
    ],
)
def test_evidence_status_is_separate_from_observed_selection(tmp_path, case, manifest, targets, expected):
    result = export(tmp_path, snapshot(case), manifest, ("--selection-complete",))
    decision, unmapped = result["accuracy_decisions"]
    assert "schema_version" not in result
    assert decision["status"] == expected
    assert decision["runner_action"] == ("skip" if expected == "match" else "run")
    assert decision["snapshot_test_ids"] == [SNAPSHOT + ".Case"]
    assert unmapped["runner_action"] == "run"
    assert unmapped["status"] == "unmapped"
    assert result["producer"]["target_htp_arch"] is None
    assert result["evidence_granularity"] == "testcase"
    assert result["decision_granularity"] == "testcase"
    digest = result.pop("payload_sha256")
    assert digest == hashlib.sha256(json.dumps(result, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def test_missing_case_and_incomplete_selection_cannot_claim_match(tmp_path):
    result = export(tmp_path, {"testsuites": []}, MANIFEST)
    assert result["accuracy_decisions"][0]["status"] == "untrusted"
    assert result["accuracy_decisions"][0]["runner_action"] == "unknown"


def test_duplicate_snapshot_identity_fails_closed(tmp_path):
    data = snapshot(PASS)
    data["testsuites"].append(data["testsuites"][0])
    result = export(tmp_path, data, MANIFEST, ("--selection-complete",))
    assert result["accuracy_decisions"][0]["status"] == "untrusted"


@pytest.mark.parametrize("errors", [1, "0", None, [], {}])
def test_root_report_errors_cannot_supply_matches(tmp_path, errors):
    data = snapshot(PASS)
    data["errors"] = errors

    result = export(tmp_path, data, MANIFEST, ("--selection-complete",))

    assert result["snapshots"][0]["status"] == "untrusted"
    assert result["accuracy_decisions"][0]["status"] == "untrusted"
    assert result["accuracy_decisions"][0]["runner_action"] == "run"


@pytest.mark.parametrize("suite", [None, [], False, 0, "invalid"])
def test_malformed_snapshot_suite_discards_partial_evidence(tmp_path, suite):
    data = snapshot(PASS)
    data["testsuites"].append(suite)

    result = export(tmp_path, data, MANIFEST)

    assert result["snapshots"][0]["status"] == "untrusted"
    assert result["accuracy_decisions"][0]["status"] == "untrusted"
    assert result["accuracy_decisions"][0]["runner_action"] == "unknown"


@pytest.mark.parametrize("profile", [True, False, {}, {"profile": "simulator"}, [], 73, "", " ", "profile/invalid"])
@pytest.mark.parametrize("targets", ["", "Clip"])
def test_invalid_manifest_profile_cannot_supply_match(tmp_path, profile, targets):
    result = export(
        tmp_path,
        snapshot(PASS),
        {**MANIFEST, "golden_profile": profile},
        ("--selection-complete",),
    )
    assert not result["versions_match"]
    assert result["producer"]["golden_profile"] is None
    assert result["golden_manifest"]["golden_profile"] is None
    assert result["accuracy_decisions"][0]["status"] == "untrusted"
    assert result["accuracy_decisions"][0]["runner_action"] == "run"


@pytest.mark.parametrize(
    "failures", [{}, "", None, False, 0, ["QNN_SNAPSHOT_DRIFT"], [{}], [{"failure": None}], [{"failure": 42}]]
)
@pytest.mark.parametrize("targets", ["", "Clip"])
def test_invalid_nested_failures_cannot_supply_match(tmp_path, failures, targets):
    result = export(
        tmp_path,
        snapshot({**PASS, "failures": failures}),
        MANIFEST,
        ("--selection-complete",),
    )
    assert result["snapshots"][0]["status"] == "untrusted"
    assert result["accuracy_decisions"][0]["status"] == "untrusted"
    assert result["accuracy_decisions"][0]["runner_action"] == "run"


@pytest.mark.parametrize("field", ["qairt_version", "ort_version"])
def test_invalid_manifest_versions_are_normalized_to_unknown(tmp_path, field):
    result = export(tmp_path, snapshot(PASS), {**MANIFEST, field: {}}, ("--selection-complete",))
    assert result["golden_manifest"][field] is None
    assert not result["versions_match"]
    assert result["accuracy_decisions"][0]["status"] == "untrusted"


def test_valid_empty_failure_array_still_supplies_match(tmp_path):
    result = export(tmp_path, snapshot({**PASS, "failures": []}), MANIFEST, ("--selection-complete",))
    assert result["accuracy_decisions"][0]["status"] == "match"


def test_pairing_excludes_other_cases_and_variants(tmp_path):
    other_variant = "QnnSnapshot_Clip_OpBuilder_QDQFloatTest"
    drift = {**PASS, "failures": [{"failure": "[QNN_SNAPSHOT_DRIFT]"}]}
    data = {
        "testsuites": [
            {"name": SNAPSHOT, "testsuite": [{"name": "Case", **PASS}, {"name": "Other", **drift}]},
            {"name": other_variant, "testsuite": [{"name": "Case", **drift}]},
        ]
    }
    result = export(
        tmp_path,
        data,
        MANIFEST,
        ("--selection-complete",),
        snapshot_list=f"{SNAPSHOT}.\n  Case\n  Other\n{other_variant}.\n  Case\n",
    )
    decision = result["accuracy_decisions"][0]
    assert decision["snapshot_test_ids"] == [SNAPSHOT + ".Case"]
    assert decision["status"] == "match"
    assert decision["runner_action"] == "skip"


@pytest.mark.parametrize(
    "session_case, expected",
    [
        (PASS, "match"),
        ({**PASS, "failures": [{"failure": "[QNN_SNAPSHOT_DRIFT]"}]}, "drift"),
        ({"status": "RUN", "result": "SKIPPED"}, "untrusted"),
        (None, "untrusted"),
    ],
)
def test_competing_snapshot_tiers_never_authorize_match(tmp_path, session_case, expected):
    session = "QnnSnapshot_Clip_SessionTest"
    data = snapshot(PASS)
    data["testsuites"].append(
        {"name": session, "testsuite": [] if session_case is None else [{"name": "Case", **session_case}]}
    )
    result = export(
        tmp_path,
        data,
        MANIFEST,
        ("--selection-complete",),
        snapshot_list=f"{SNAPSHOT}.\n  Case\n{session}.\n  Case\n",
    )
    assert result["accuracy_decisions"][0]["snapshot_test_ids"] == []
    assert result["accuracy_decisions"][0]["status"] == "unmapped"
    assert result["accuracy_decisions"][0]["runner_action"] == "run"


def test_partial_group_drift_preserves_independent_testcase_evidence(tmp_path):
    drift = {**PASS, "failures": [{"failure": "[QNN_SNAPSHOT_DRIFT]"}]}
    data = {"testsuites": [{"name": SNAPSHOT, "testsuite": [{"name": "Case", **PASS}, {"name": "Other", **drift}]}]}
    result = export(
        tmp_path,
        data,
        MANIFEST,
        ("--selection-complete",),
        snapshot_list=f"{SNAPSHOT}.\n  Case\n  Other\n",
        accuracy_list=f"{ACCURACY}.\n  Case\n  Other\n  Unpaired\n",
    )
    decisions = {case["accuracy_test_id"]: case for case in result["accuracy_decisions"]}
    assert decisions[ACCURACY + ".Case"]["status"] == "match"
    assert decisions[ACCURACY + ".Other"]["status"] == "drift"
    assert decisions[ACCURACY + ".Unpaired"]["status"] == "unmapped"
    assert decisions[ACCURACY + ".Unpaired"]["snapshot_test_ids"] == []
    assert decisions[ACCURACY + ".Case"]["runner_action"] == "skip"
    assert decisions[ACCURACY + ".Other"]["runner_action"] == "run"
    assert decisions[ACCURACY + ".Unpaired"]["runner_action"] == "run"


def test_same_group_without_exact_pair_is_unmapped(tmp_path):
    data = {"testsuites": [{"name": SNAPSHOT, "testsuite": [{"name": "Other", **PASS}]}]}
    result = export(
        tmp_path,
        data,
        MANIFEST,
        ("--selection-complete",),
        snapshot_list=f"{SNAPSHOT}.\n  Other\n",
    )
    decision = result["accuracy_decisions"][0]
    assert decision["snapshot_test_ids"] == []
    assert decision["status"] == "unmapped"
    assert decision["runner_action"] == "run"


@pytest.mark.parametrize("mode", ["force_accuracy", "generate_goldens"])
def test_full_execution_modes_never_skip_matches(tmp_path, mode):
    result = export(tmp_path, snapshot(PASS), MANIFEST, ("--selection-complete", f"--mode={mode}"))
    assert result["accuracy_decisions"][0]["status"] == "match"
    assert all(case["runner_action"] == "run" for case in result["accuracy_decisions"])


def test_nonzero_snapshot_exit_without_recorded_failure_cannot_skip(tmp_path):
    result = export(tmp_path, snapshot(PASS), MANIFEST, ("--selection-complete", "--snapshot-exit=2"))
    assert all(case["runner_action"] == "run" for case in result["accuracy_decisions"])


def test_selected_filter_contains_drift_and_unmapped_but_not_match(tmp_path):
    data = {
        "testsuites": [
            {
                "name": SNAPSHOT,
                "testsuite": [
                    {"name": "Case", **PASS},
                    {"name": "Other", **PASS, "failures": [{"failure": "QNN_SNAPSHOT_DRIFT"}]},
                ],
            }
        ]
    }
    filter_file = tmp_path / "filter.txt"
    export(
        tmp_path,
        data,
        MANIFEST,
        ("--selection-complete",),
        snapshot_list=f"{SNAPSHOT}.\n  Case\n  Other\n",
        accuracy_list=f"{ACCURACY}.\n  Case\n  Other\n  Unpaired\n",
    )
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT.with_name("select_accuracy_from_routing.py")),
            f"--verdict={tmp_path / 'result.json'}",
            f"--accuracy-list={tmp_path / 'accuracy.txt'}",
            f"--output={filter_file}",
            "--source-commit=" + "a" * 40,
            "--qairt-version=2.52",
            "--ort-version=1.30",
        ],
        check=True,
    )
    assert filter_file.read_text().split(":") == [ACCURACY + ".Other", ACCURACY + ".Unpaired"]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX fake executable fixture")
@pytest.mark.parametrize("drift, accuracy_exit", [(False, 0), (True, 0), (True, 1)])
def test_runner_exports_observed_selection_and_preserves_exit(tmp_path, drift, accuracy_exit):
    binary_dir = tmp_path / "build" / "Release"
    binary_dir.mkdir(parents=True)
    provider = binary_dir / "onnxruntime_provider_test"
    provider.write_text(
        f"""#!{sys.executable}
import json
import os
import sys
from pathlib import Path
args = sys.argv[1:]
is_snapshot = any('QnnSnapshot_' in arg for arg in args)
if '--gtest_list_tests' in args:
    print('{SNAPSHOT}.' if is_snapshot else '{ACCURACY}.')
    print('  Case')
    raise SystemExit(0)
with Path(os.environ['FAKE_EXECUTION_LOG']).open('a') as log:
    log.write(json.dumps(args) + '\\n')
case = {{'name': 'Case', 'status': 'RUN', 'result': 'COMPLETED'}}
if is_snapshot and {drift!r}:
    case['failures'] = [{{'failure': '[QNN_SNAPSHOT_DRIFT]'}}]
suite = {{'name': '{SNAPSHOT}' if is_snapshot else '{ACCURACY}',
          'failures': int(is_snapshot and {drift!r}), 'errors': 0, 'testsuite': [case]}}
output = next(arg.removeprefix('--gtest_output=json:') for arg in args if arg.startswith('--gtest_output=json:'))
Path(output).write_text(json.dumps({{'testsuites': [suite]}}))
raise SystemExit(int({drift!r}) if is_snapshot else {accuracy_exit})
"""
    )
    provider.chmod(0o755)
    output = tmp_path / "routing.json"
    output.write_text("stale result")
    command = ["bash", str(RUNNER), f"--build-dir={binary_dir}"]
    execution_log = tmp_path / "executions.log"
    github_output = tmp_path / "github_output"
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    (sdk / "sdk.yaml").write_text("version: 2.52\n")
    (binary_dir / "CMakeCache.txt").write_text(f"onnxruntime_QNN_HOME:PATH={sdk}\n")
    ort = binary_dir / "_deps/ort_core-src"
    ort.mkdir(parents=True)
    (ort / "VERSION_NUMBER").write_text("1.30\n")
    golden = tmp_path / "goldens"
    golden.mkdir()
    (golden / "manifest.json").write_text(json.dumps(MANIFEST))
    env = os.environ | {
        "PYTHON_BIN": sys.executable,
        "FAKE_EXECUTION_LOG": str(execution_log),
        "GITHUB_OUTPUT": str(github_output),
        "QNN_UT_SNAPSHOT_GOLDEN_DIR": str(golden),
    }
    baseline = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
    baseline_execution = execution_log.read_text()
    execution_log.unlink()
    actual = subprocess.run(
        [*command, f"--emit-routing-result={output}"], env=env, capture_output=True, text=True, check=False
    )
    assert baseline.returncode == actual.returncode == accuracy_exit
    result = json.loads(output.read_text())
    assert result["selection_complete"]
    assert result["accuracy_decisions"][0]["runner_action"] == ("run" if drift else "skip")
    assert result["runner_exit_code"] == accuracy_exit
    assert execution_log.read_text() == baseline_execution

    def published_outputs():
        if not github_output.exists():
            return {}
        return dict(line.split("=", 1) for line in github_output.read_text().splitlines())

    assert published_outputs()["routing_result_path"] == str(output)

    # A failed write must preserve the same test outcome and leave no usable file.
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory")
    github_output.unlink()
    execution_log.unlink()
    failed_export = subprocess.run(
        [*command, f"--emit-routing-result={blocker / 'routing.json'}"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert failed_export.returncode == accuracy_exit
    assert "Routing artifact export failed" in failed_export.stderr
    assert execution_log.read_text() == baseline_execution
    assert "routing_result_path" not in published_outputs()

    # Preparation errors at the output or temporary path must not stop tests.
    output_directory = tmp_path / "output-directory"
    output_directory.mkdir()
    temporary_blocked = tmp_path / "temporary-blocked.json"
    temporary_blocked.with_suffix(".json.tmp").mkdir()
    for destination in (output_directory, temporary_blocked):
        execution_log.unlink()
        preparation_failure = subprocess.run(
            [*command, f"--emit-routing-result={destination}"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert preparation_failure.returncode == accuracy_exit
        assert execution_log.read_text() == baseline_execution
        assert "Routing artifact preparation failed" in preparation_failure.stderr
        assert "routing_result_path" not in published_outputs()

    # Inject canonicalization/cleanup failure for a regular stale destination.
    for tool, content in (
        ("realpath", '#!/bin/sh\nif [ "$1" = "-m" ]; then exit 73; fi\nexec /usr/bin/realpath "$@"\n'),
        ("rm", '#!/bin/sh\ncase "$*" in *routing.json*) exit 73 ;; esac\nexec /bin/rm "$@"\n'),
    ):
        fault_bin = tmp_path / tool
        fault_bin.mkdir()
        executable = fault_bin / tool
        executable.write_text(content)
        executable.chmod(0o755)
        output.write_text("stale result")
        execution_log.unlink()
        preparation_failure = subprocess.run(
            [*command, f"--emit-routing-result={output}"],
            env=env | {"PATH": str(fault_bin) + os.pathsep + env["PATH"]},
            capture_output=True,
            text=True,
            check=False,
        )
        assert preparation_failure.returncode == accuracy_exit
        assert execution_log.read_text() == baseline_execution
        assert output.read_text() == "stale result"
        assert "routing_result_path" not in published_outputs()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX workflow shell fixture")
@pytest.mark.parametrize("preparation_fails", [False, True])
def test_ci_observation_directory_preparation_and_scoped_cleanup(tmp_path, preparation_fails):
    workflow_path = RUNNER.parents[3] / ".github/workflows/qualcomm-internal-build-and-test-single-os.yml"
    workflow = yaml.safe_load(workflow_path.read_text())
    steps = workflow["jobs"]["build"]["steps"]
    step = next(item for item in steps if item.get("id") == "linux_observation_directory")
    upload = next(item for item in steps if item.get("name") == "Upload Linux snapshot routing result")
    cleanup = next(item for item in steps if item.get("name") == "Clean up routing output directory")
    assert upload["with"]["path"] == "${{ steps.linux_snapshot_routing.outputs.routing_result_path }}"
    assert "outputs.routing_result_path != ''" in upload["if"]
    assert "always()" in cleanup["if"]

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_bash = fake_bin / "bash"
    execution_log = tmp_path / "command.log"
    fake_bash.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$FAKE_EXECUTION_LOG"\nexit "$FAKE_TEST_EXIT"\n')
    fake_bash.chmod(0o755)
    if preparation_fails:
        fake_mkdir = fake_bin / "mkdir"
        fake_mkdir.write_text("#!/bin/sh\nexit 73\n")
        fake_mkdir.chmod(0o755)
    github_output = tmp_path / "github_output"
    env = os.environ | {
        "PATH": str(fake_bin) + os.pathsep + os.environ["PATH"],
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_RUN_ID": "123",
        "GITHUB_RUN_ATTEMPT": "2",
        "GITHUB_OUTPUT": str(github_output),
        "GITHUB_WORKSPACE": str(tmp_path),
        "BUILD_DIR_ARCH": "x86_64-internal-symbols",
        "BUILD_CONFIG_DIR": "Release",
        "FAKE_EXECUTION_LOG": str(execution_log),
        "FAKE_TEST_EXIT": "0",
    }
    result = subprocess.run(
        ["/bin/bash", "-e", "-o", "pipefail", "-c", step["run"]],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert not execution_log.exists()  # preparation must not invoke a test runner
    if preparation_fails:
        assert not github_output.exists()
        assert "Could not prepare routing observation" in result.stdout
    else:
        outputs = dict(line.split("=", 1) for line in github_output.read_text().splitlines())
        directory = Path(outputs["routing_dir"])
        assert outputs["ready"] == "true"
        assert directory.parent == tmp_path
        assert directory.name == "qnn-routing-123-2"
        cleanup_env = env | {"QNN_ROUTING_OUTPUT_DIR": str(directory)}
        unrelated = tmp_path / "keep.txt"
        unrelated.write_text("unrelated")
        fake_rm = fake_bin / "rm"
        fake_rm.write_text("#!/bin/sh\nexit 73\n")
        fake_rm.chmod(0o755)
        cleanup_failure = subprocess.run(
            ["/bin/bash", "-e", "-o", "pipefail", "-c", cleanup["run"]],
            env=cleanup_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert cleanup_failure.returncode == 0
        assert "Routing directory cleanup failed" in cleanup_failure.stdout
        assert directory.exists()
        fake_rm.unlink()
        cleaned = subprocess.run(
            ["/bin/bash", "-e", "-o", "pipefail", "-c", cleanup["run"]],
            env=cleanup_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert cleaned.returncode == 0
        assert not directory.exists()
        assert unrelated.read_text() == "unrelated"
