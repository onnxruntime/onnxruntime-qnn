# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Run both Linux entry points against the same hermetic provider inventory."""

import hashlib
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[4]
RUNNER = REPO / "qcom/scripts/all/run_snapshot_routing.sh"
COVERAGE = REPO / "qcom/scripts/linux/generate_coverage.sh"
ACCURACY = "QnnAcc_Clip_AccuracyTest"


@pytest.fixture
def provider(tmp_path):
    build = tmp_path / "build/linux-x86_64_ubuntu_22_04-internal-symbols/Release"
    build.mkdir(parents=True)
    (build / "coverage.gcno").touch()
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    (sdk / "sdk.yaml").write_text("version: 2.52\n")
    (build / "CMakeCache.txt").write_text(f"onnxruntime_QNN_HOME:PATH={sdk}\n")
    ort = build / "_deps/ort_core-src"
    ort.mkdir(parents=True)
    (ort / "VERSION_NUMBER").write_text("1.30\n")
    golden = tmp_path / "goldens"
    golden.mkdir()
    (golden / "manifest.json").write_text(
        json.dumps(
            {
                "qairt_version": "2.52",
                "ort_version": "1.30",
                "golden_profile": "linux-x86_64-htp-simulator",
            }
        )
    )
    log = tmp_path / "executions.jsonl"
    binary = build / "onnxruntime_provider_test"
    binary.write_text(f"""#!{sys.executable}
import fnmatch, json, os, sys
from pathlib import Path
inventory = {{
 'QnnHTPBackendTests': ['Legacy'], 'QnnUnit_CoreTest': ['Core'], 'QnnInteg_CoreTest': ['Public'],
 'QnnSnapshot_Clip_OpBuilderTest': ['Match', 'Drift'],
 'QnnSnapshot_Clip_SessionTest': ['Both'],
 '{ACCURACY}': ['Match', 'Drift', 'Both', 'Unpaired'],
}}
missing = os.environ.get('MISSING_ACCURACY', '')
if missing == 'empty': inventory.pop('{ACCURACY}')
elif missing == 'group':
 inventory.pop('{ACCURACY}')
 inventory['QnnAcc_Tile_AccuracyTest'] = ['Unrelated']
elif missing == 'case': inventory['{ACCURACY}'].remove('Drift')
elif missing == 'variant': inventory['QnnAcc_Clip_Accuracy_QDQTest'] = inventory.pop('{ACCURACY}')
elif missing == 'matched': inventory['{ACCURACY}'].remove('Match')
if os.environ.get('EXTRA_ACCURACY') == '1': inventory['QnnAcc_Clip_GraphIoTest'] = ['Independent']
if os.environ.get('EXTRA_INTEGRATION') == '1':
 inventory['QnnInteg_Clip_IntegrationTest'] = ['Match', 'Drift', 'Unpaired']
 inventory['{ACCURACY}'] = ['Both', 'Unpaired']
if os.environ.get('GRAPH_COLLISION') == '1': inventory['QnnSnapshot_Clip_OpBuilderTest'].append('Both')
args = sys.argv[1:]
flt = next((a.split('=',1)[1] for a in args if a.startswith('--gtest_filter=')), '*')
positive, _, negative = flt.partition('-')
def selected(name):
 return any(fnmatch.fnmatchcase(name,p) for p in (positive or '*').split(':')) and not any(fnmatch.fnmatchcase(name,p) for p in negative.split(':') if p)
if '--gtest_list_tests' in args:
 if os.environ.get('FAIL_TARGET_LIST') == '1' and 'QnnInteg_' in flt: sys.exit(99)
 for suite,names in inventory.items():
  chosen = [n for n in names if selected(suite+'.'+n)]
  if chosen:
   print(suite+'.')
   for n in chosen: print('  '+n)
 sys.exit(0)
mode = os.environ.get('FAKE_MODE', 'match')
report = {{'testsuites': []}}
rc = 0
for suite,names in inventory.items():
 cases = []
 for name in names:
  identity = suite+'.'+name
  if not selected(identity): continue
  with Path(os.environ['FAKE_LOG']).open('a') as f: f.write(json.dumps(identity)+'\\n')
  case = {{'name':name,'status':'RUN','result':'COMPLETED'}}
  if suite.startswith('QnnSnapshot_'):
   if mode == 'absent' or (mode == 'session_skip' and '_Session' in suite): case['result']='SKIPPED'
   elif name == 'Drift' and mode in ('mixed','error'):
    case['failures']=[{{'failure':'QNN_SNAPSHOT_DRIFT' if mode == 'mixed' else 'Backend initialization failed'}}]
    rc=1
  if name == 'Unpaired' and os.environ.get('ACCURACY_FAIL') == '1': rc=1
  cases.append(case)
 if cases: report['testsuites'].append({{'name':suite,'testsuite':cases,'errors':0}})
has_snapshot = any(s['name'].startswith('QnnSnapshot_') for s in report['testsuites'])
if has_snapshot and mode == 'root_error': report['errors'] = 1
if has_snapshot and mode == 'suite_error': report['testsuites'][0]['errors'] = 1
if has_snapshot and mode == 'case_error': report['testsuites'][0]['testsuite'][0]['errors'] = ['Backend error']
out = next((a.split('json:',1)[1] for a in args if a.startswith('--gtest_output=json:')), None)
if out and not (has_snapshot and mode in ('missing', 'timeout', 'crash')):
 Path(out).write_text('{{' if mode == 'malformed' and has_snapshot else json.dumps(report))
if has_snapshot and mode in ('missing', 'malformed'): rc=1
if has_snapshot and mode == 'timeout': rc=124
if has_snapshot and mode == 'crash': rc=139
sys.exit(rc)
""")
    binary.chmod(0o755)
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    tools = tmp_path / "tools"
    tools.mkdir()
    (fake_bin / "python3").write_text(f'''#!/bin/bash
if [ "${{1:-}}" = "{REPO}/qcom/scripts/all/package_manager.py" ]; then
 case " $* " in *" --print-bin-dir "*) echo "{tools}" ;; esac
 exit 0
fi
exec "{sys.executable}" "$@"
''')
    (fake_bin / "python3").chmod(0o755)
    (tools / "lcov").write_text(f"""#!{sys.executable}
import json, sys
from pathlib import Path
a=sys.argv[1:]
if '--version' in a: print('lcov fake'); sys.exit(0)
if '--capture' in a:
 with Path({str(log)!r}).open('a') as f: f.write(json.dumps('coverage-capture')+'\\n')
if '--output-file' in a: Path(a[a.index('--output-file')+1]).touch()
""")
    (tools / "genhtml").write_text(f"""#!{sys.executable}
import sys
from pathlib import Path
a=sys.argv[1:]
Path(a[a.index('--output-directory')+1]).mkdir(parents=True,exist_ok=True)
""")
    (tools / "lcov_cobertura").write_text(f"""#!{sys.executable}
import sys
from pathlib import Path
a=sys.argv[1:]
Path(a[a.index('--output')+1]).write_text('<coverage/>')
""")
    for tool in tools.iterdir():
        tool.chmod(0o755)
    env = os.environ | {
        "PYTHON_BIN": sys.executable,
        "FAKE_LOG": str(log),
        "QNN_UT_SNAPSHOT_GOLDEN_DIR": str(golden),
        "PATH": str(fake_bin) + os.pathsep + os.environ["PATH"],
        "ORT_BUILD_TOOLS_PATH": str(tmp_path / "packages"),
    }
    for key in ("GITHUB_OUTPUT", "GITHUB_ENV", "GITHUB_STEP_SUMMARY"):
        env.pop(key, None)
    return build, env, log


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX Linux provider fixture")
@pytest.mark.parametrize(
    "mode,force,expected,exit_code",
    [
        ("match", False, {"Unpaired"}, 0),
        ("mixed", False, {"Drift", "Unpaired"}, 0),
        ("session_skip", False, {"Both", "Unpaired"}, 0),
        ("absent", False, {"Match", "Drift", "Both", "Unpaired"}, 0),
        ("match", True, {"Match", "Drift", "Both", "Unpaired"}, 0),
        ("malformed", False, {"Match", "Drift", "Both", "Unpaired"}, 1),
        ("error", False, {"Match", "Drift", "Both", "Unpaired"}, 1),
        ("timeout", False, {"Match", "Drift", "Both", "Unpaired"}, 124),
        ("crash", False, {"Match", "Drift", "Both", "Unpaired"}, 139),
        ("root_error", False, {"Match", "Drift", "Both", "Unpaired"}, 0),
        ("suite_error", False, {"Match", "Drift", "Both", "Unpaired"}, 0),
        ("case_error", False, {"Match", "Drift", "Both", "Unpaired"}, 0),
    ],
)
def test_linux_and_coverage_share_inventory_selection_and_failure_paths(provider, mode, force, expected, exit_code):
    build, env, log = provider
    env = env | {"FAKE_MODE": mode}
    if mode == "absent":
        env = env | {"QNN_UT_SNAPSHOT_GOLDEN_DIR": str(build / "absent-goldens")}
    baseline = subprocess.run(
        [
            "bash",
            "-c",
            'source qcom/scripts/linux/qnn_test_stages.sh; qnn_run_provider "$1" "$2" --gtest_filter="*:-${QNN_NON_ROUTED_EXCLUSIONS}"',
            "fixture",
            str(build / "onnxruntime_provider_test"),
            str(build),
        ],
        cwd=REPO,
        env=env,
        check=False,
    )
    assert baseline.returncode == 0
    options = ["--force-accuracy"] if force else []
    regular = subprocess.run(
        ["bash", str(RUNNER), f"--build-dir={build}", *options],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert regular.returncode == exit_code, regular.stderr
    if exit_code:
        assert "=== FAIL: Snapshot execution failed" in regular.stderr
        assert "=== PASS" not in regular.stderr
        assert "Action: Run with --generate-goldens" not in regular.stderr
    else:
        assert "=== PASS" in regular.stderr
    regular_events = [json.loads(line) for line in log.read_text().splitlines()]
    assert {name.split(".")[-1] for name in regular_events if name.startswith(ACCURACY)} == expected
    accuracy_report = ET.parse(build / "snapshot_accuracy_results/accuracy.results.xml").getroot()
    assert accuracy_report.get("tests") == "5"  # four Accuracy and one ordinary Integration
    assert {
        case.get("name")
        for case in accuracy_report.findall("testsuite/testcase")
        if case.get("classname") == ACCURACY and case.find("skipped") is None
    } == expected
    log.unlink()
    coverage = subprocess.run(
        ["bash", str(COVERAGE), f"--build-dir={build.parent}", "--config=Release", *options],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert coverage.returncode == (1 if exit_code else 0), coverage.stderr
    coverage_events = [json.loads(line) for line in log.read_text().splitlines()]
    assert coverage_events[-1] == "coverage-capture"
    assert coverage_events[:-1] == regular_events
    assert len(coverage_events[:-1]) == len(set(coverage_events[:-1]))
    assert (build / "coverage/coverage.xml").exists()
    coverage_report = ET.parse(build / "snapshot_accuracy_results/accuracy.results.xml").getroot()
    assert ET.tostring(coverage_report) == ET.tostring(accuracy_report)


def test_active_ubuntu_caller_assigns_each_tier_to_one_owner():
    workflow = yaml.safe_load((REPO / ".github/workflows/qualcomm-internal-build-and-test-single-os.yml").read_text())
    caller = yaml.safe_load((REPO / ".github/workflows/qualcomm-internal-build-and-test.yml").read_text())
    active = next(
        job["with"]
        for job in caller["jobs"].values()
        if job.get("with", {}).get("target_arch") == "x86_64_ubuntu_22_04"
    )
    assert active["qnn_internal_test_symbols"] and active["run_tests"] and active["build_test_same_runner"]
    steps = workflow["jobs"]["build"]["steps"]
    baseline = next(step for step in steps if step.get("id") == "platform_validation")
    routed = next(step for step in steps if step.get("id") == "linux_snapshot_routing")
    assert "x86_64_ubuntu_22_04" in baseline["env"]["QNN_UT_SNAPSHOT_ROUTING"]
    assert "x86_64_ubuntu_22_04" in routed["if"]
    assert "outputs.ready" not in routed["if"]  # artifact preparation cannot suppress owned tests
    assert "run_snapshot_routing.sh" in routed["run"]
    assert "observe_provider_routing.py" not in str(steps)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX Linux provider fixture")
@pytest.mark.parametrize(
    "mutation,expected_exit",
    [
        ("source", 0),
        ("versions", 0),
        ("observation", 0),
        ("incomplete", 0),
        ("runner_failure", 0),
        ("missing_runner_outcome", 0),
        ("unexpected_snapshot_exit", 0),
        ("digest", 1),
        ("inventory", 1),
        ("pair_type", 1),
    ],
)
def test_selector_rejects_untrusted_or_incomplete_verdicts(provider, mutation, expected_exit):
    build, env, _ = provider
    subprocess.run(
        ["bash", str(RUNNER), f"--build-dir={build}"], cwd=REPO, env=env, capture_output=True, text=True, check=True
    )
    results = build / "snapshot_accuracy_results"
    verdict = results / "selection.json"
    data = json.loads(verdict.read_text())
    source = data["producer"]["source_commit_sha"]
    if mutation == "source":
        data["producer"]["source_commit_sha"] = "0" * 40
    elif mutation == "versions":
        data["producer"]["qairt_version"] = "different"
    elif mutation == "observation":
        data["mode"] = "provider_observation"
    elif mutation == "incomplete":
        data["selection_complete"] = False
    elif mutation == "runner_failure":
        data["runner_exit_code"] = 1
    elif mutation == "missing_runner_outcome":
        data.pop("runner_exit_code")
    elif mutation == "unexpected_snapshot_exit":
        data["snapshot_exit_code"] = 124
    elif mutation == "inventory":
        data["accuracy_decisions"].pop()
    elif mutation == "pair_type":
        data["accuracy_decisions"][0]["snapshot_test_ids"] = {}
    if mutation != "digest":
        data.pop("payload_sha256")
        data["payload_sha256"] = hashlib.sha256(
            json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    else:
        data["mode"] = "tampered"
    verdict.write_text(json.dumps(data))
    output = results / "rejected-filter.txt"
    actual = subprocess.run(
        [
            sys.executable,
            str(REPO / "qcom/scripts/all/select_tests_from_routing.py"),
            f"--verdict={verdict}",
            f"--target-list={results / 'routing_accuracy_tests.txt'}",
            f"--output={output}",
            f"--source-commit={source}",
            "--qairt-version=2.52",
            "--ort-version=1.30",
        ],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert actual.returncode == expected_exit, actual.stderr
    if expected_exit:
        assert not output.exists()
    else:
        assert set(output.read_text().split(":")) == {"QnnInteg_CoreTest.Public"} | {
            f"{ACCURACY}.{name}" for name in ("Match", "Drift", "Both", "Unpaired")
        }


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX Linux provider fixture")
@pytest.mark.parametrize("artifact_ready,upstream_exit", [(False, "0"), (True, "0"), (True, "1")])
def test_actual_routing_step_runs_without_artifact_and_records_baseline_failure(
    provider, artifact_ready, upstream_exit
):
    build, env, log = provider
    workflow = yaml.safe_load((REPO / ".github/workflows/qualcomm-internal-build-and-test-single-os.yml").read_text())
    step = next(step for step in workflow["jobs"]["build"]["steps"] if step.get("id") == "linux_snapshot_routing")
    output = build.parents[2] / "github-output"
    artifact_dir = build.parents[2] / "artifact"
    artifact_dir.mkdir()
    actual = subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        cwd=REPO,
        env=env
        | {
            "GITHUB_WORKSPACE": str(build.parents[2]),
            "BUILD_DIR_ARCH": "x86_64_ubuntu_22_04-internal-symbols",
            "BUILD_CONFIG_DIR": "Release",
            "GITHUB_OUTPUT": str(output),
            "QNN_ROUTING_OUTPUT_DIR": str(artifact_dir),
            "QNN_ROUTING_OUTPUT_READY": str(artifact_ready).lower(),
            "QNN_ROUTING_UPSTREAM_EXIT": upstream_exit,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert actual.returncode == 0, actual.stderr
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert sum(name.startswith("QnnSnapshot_") for name in events) == 3
    assert [name for name in events if name.startswith(ACCURACY)] == [ACCURACY + ".Unpaired"]
    outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert Path(outputs["snapshot_junit_path"]).exists()
    assert Path(outputs["accuracy_junit_path"]).exists()
    if artifact_ready:
        result_path = Path(outputs["routing_result_path"])
        result = json.loads(result_path.read_text())
        assert result["runner_exit_code"] == int(upstream_exit)
    else:
        assert "routing_result_path" not in outputs
        assert not (artifact_dir / "accuracy_routing.json").exists()


@pytest.mark.parametrize("exit_code,expected", [(1, 0), (2, 1), (124, 1), (139, 1)])
def test_crash_or_timeout_cannot_be_reclassified_as_golden_drift(tmp_path, exit_code, expected):
    report = tmp_path / "snapshot.json"
    report.write_text(json.dumps({"testsuites": [{"testsuite": [{"failures": [{"failure": "QNN_SNAPSHOT_DRIFT"}]}]}]}))
    actual = subprocess.run(
        [
            sys.executable,
            str(REPO / "qcom/scripts/all/select_tests_from_routing.py"),
            f"--snapshot-json={report}",
            f"--snapshot-exit={exit_code}",
            "--check-snapshot-exit",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert actual.returncode == expected, actual.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX Linux provider fixture")
def test_failed_selection_does_not_reuse_a_previous_verdict(provider):
    build, env, log = provider
    command = ["bash", str(RUNNER), f"--build-dir={build}"]
    subprocess.run(command, cwd=REPO, env=env, capture_output=True, text=True, check=True)
    results = build / "snapshot_accuracy_results"
    assert (results / "selection.json").exists()
    log.unlink()
    failed = subprocess.run(
        command, cwd=REPO, env=env | {"FAKE_MODE": "error"}, capture_output=True, text=True, check=False
    )
    assert failed.returncode == 1
    assert not (results / "selection.json").exists()
    assert not (results / "accuracy_filter.txt").exists()
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert sum(name.startswith(ACCURACY) for name in events) == 4


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX Linux provider fixture")
@pytest.mark.parametrize("caller", ["runner", "coverage"])
@pytest.mark.parametrize(
    "missing,expected_exit", [("empty", 1), ("group", 1), ("case", 1), ("variant", 1), ("matched", 1)]
)
def test_all_snapshots_require_exact_accuracy_partners(provider, caller, missing, expected_exit):
    build, env, log = provider
    env = env | {"MISSING_ACCURACY": missing, "FAKE_MODE": "match" if missing == "matched" else "mixed"}
    if caller == "runner":
        command = ["bash", str(RUNNER), f"--build-dir={build}"]
    else:
        command = [
            "bash",
            str(COVERAGE),
            f"--build-dir={build.parent}",
            "--config=Release",
            f"--output-dir={build / 'coverage'}",
        ]
    result = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
    assert result.returncode == expected_exit, result.stdout + result.stderr
    if expected_exit:
        assert "Missing executable Accuracy or Integration partners" in result.stdout + result.stderr
        assert "Routing setup failed" in result.stdout + result.stderr
    if caller == "coverage":
        assert "coverage-capture" in log.read_text()
        assert (build / "coverage/coverage.xml").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX Linux provider fixture")
@pytest.mark.parametrize("caller", ["runner", "coverage"])
def test_independent_accuracy_suite_runs_without_disabling_paired_skips(provider, caller):
    build, env, log = provider
    env = env | {"EXTRA_ACCURACY": "1", "FAKE_MODE": "match"}
    if caller == "runner":
        command = ["bash", str(RUNNER), f"--build-dir={build}"]
        verdict = build / "snapshot_accuracy_results/selection.json"
    else:
        command = [
            "bash",
            str(COVERAGE),
            f"--build-dir={build.parent}",
            "--config=Release",
            f"--output-dir={build / 'coverage'}",
        ]
        verdict = build / "accuracy_routing.json"
    result = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    decisions = {d["accuracy_test_id"]: d for d in json.loads(verdict.read_text())["accuracy_decisions"]}
    independent = "QnnAcc_Clip_GraphIoTest.Independent"
    assert decisions[independent]["status"] == "unmapped"
    assert decisions[independent]["runner_action"] == "run"
    assert decisions[f"{ACCURACY}.Match"]["runner_action"] == "skip"
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert independent in events
    assert f"{ACCURACY}.Match" not in events


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX Linux provider fixture")
@pytest.mark.parametrize("mode,snapshot_exit", [("missing", 1), ("malformed", 1), ("timeout", 124)])
def test_coverage_preserves_routing_evidence_after_full_accuracy_fallback(provider, mode, snapshot_exit):
    build, env, log = provider
    verdict = build / "accuracy_routing.json"
    verdict.write_text('{"stale": true}')
    result = subprocess.run(
        ["bash", str(COVERAGE), f"--build-dir={build.parent}", "--config=Release"],
        cwd=REPO,
        env=env | {"FAKE_MODE": mode},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "shared verdict selection failed" in result.stderr
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert {name for name in events if name.startswith(ACCURACY)} == {
        f"{ACCURACY}.{name}" for name in ("Match", "Drift", "Both", "Unpaired")
    }
    assert events[-1] == "coverage-capture"
    data = json.loads(verdict.read_text())
    assert data["selection_complete"] is False
    assert data["snapshot_exit_code"] == snapshot_exit
    assert data["runner_exit_code"] == result.returncode
    assert all(case["status"] == "untrusted" for case in data["snapshots"])
    assert all(case["runner_action"] == "unknown" for case in data["accuracy_decisions"])
    assert (build / "accuracy_results.json").is_file()
    assert (build / "coverage/coverage.xml").is_file()


@pytest.mark.parametrize("caller", ["runner", "coverage"])
@pytest.mark.parametrize(
    "mode,option",
    [
        ("match", ""),
        ("mixed", ""),
        ("absent", ""),
        ("error", ""),
        ("match", "--force-accuracy"),
        ("match", "inventory_failure"),
        ("match", "graph_collision"),
    ],
)
def test_mixed_accuracy_integration_and_ordinary_tests_execute_once(provider, caller, mode, option):
    build, env, log = provider
    env |= {"EXTRA_INTEGRATION": "1", "FAKE_MODE": mode}
    if option == "inventory_failure":
        env["FAIL_TARGET_LIST"] = "1"
    if option == "graph_collision":
        env["GRAPH_COLLISION"] = "1"
    args = ["--force-accuracy"] if option == "--force-accuracy" else []
    if caller == "runner":
        baseline = subprocess.run(
            [
                "bash",
                "-c",
                'source qcom/scripts/linux/qnn_test_stages.sh; qnn_run_provider "$1" "$2" --gtest_filter="-${QNN_NON_ROUTED_EXCLUSIONS}"',
                "fixture",
                str(build / "onnxruntime_provider_test"),
                str(build),
            ],
            cwd=REPO,
            env=env,
            capture_output=True,
            check=False,
        )
        assert baseline.returncode == 0
        command = ["bash", str(RUNNER), f"--build-dir={build}", *args]
    else:
        command = ["bash", str(COVERAGE), f"--build-dir={build.parent}", "--config=Release", *args]
    result = subprocess.run(command, cwd=REPO, env=env, capture_output=True, text=True, check=False)
    assert result.returncode == (1 if mode == "error" or option == "inventory_failure" else 0), result.stderr
    events = [json.loads(line) for line in log.read_text().splitlines()]
    if caller == "coverage":
        assert events.pop() == "coverage-capture"
    assert len(events) == len(set(events)), "ordinary and routed execution must not overlap"
    ordinary = {
        "QnnHTPBackendTests.Legacy",
        "QnnUnit_CoreTest.Core",
        "QnnInteg_CoreTest.Public",
        "QnnInteg_Clip_IntegrationTest.Unpaired",
    }
    assert ordinary <= set(events)
    expected_targets = {f"{ACCURACY}.Unpaired"}
    full_run = mode in ("absent", "error") or option in ("--force-accuracy", "inventory_failure")
    if full_run:
        expected_targets |= {
            f"{ACCURACY}.Both",
            "QnnInteg_Clip_IntegrationTest.Match",
            "QnnInteg_Clip_IntegrationTest.Drift",
        }
    elif mode == "mixed":
        expected_targets.add("QnnInteg_Clip_IntegrationTest.Drift")
    elif option == "graph_collision":
        expected_targets.add(f"{ACCURACY}.Both")
    actual_targets = {
        identity for identity in events if identity.startswith((ACCURACY, "QnnInteg_Clip_IntegrationTest"))
    }
    assert actual_targets == expected_targets | {"QnnInteg_Clip_IntegrationTest.Unpaired"}
    xml = ET.parse(build / "snapshot_accuracy_results/accuracy.results.xml").getroot()
    cases = {case.get("classname") + "." + case.get("name"): case for case in xml.findall("testsuite/testcase")}
    for identity in actual_targets | {"QnnInteg_CoreTest.Public"}:
        assert cases[identity].find("skipped") is None
    if mode == "match" and not full_run:
        assert cases["QnnInteg_Clip_IntegrationTest.Match"].find("skipped") is not None
    if option != "inventory_failure" and mode != "error":
        summary = (
            (build / "snapshot_accuracy_results/accuracy_gate_summary.txt")
            if caller == "runner"
            else (build / "accuracy_gate_summary.txt")
        )
        assert "ordinary Integration 2" in summary.read_text()
    if not full_run:
        assert xml.get("tests") == "6"  # two Accuracy, three Integration and one general Integration
    if option != "inventory_failure":
        assert events.index("QnnInteg_Clip_IntegrationTest.Unpaired") < events.index(
            "QnnSnapshot_Clip_OpBuilderTest.Match"
        )


def test_coverage_skip_accuracy_keeps_all_integration(provider):
    build, env, log = provider
    result = subprocess.run(
        [
            "bash",
            str(COVERAGE),
            f"--build-dir={build.parent}",
            "--config=Release",
            "--skip-accuracy",
        ],
        cwd=REPO,
        env=env | {"EXTRA_INTEGRATION": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(events) == len(set(events))
    assert not any(identity.startswith("QnnAcc_") for identity in events)
    assert {identity for identity in events if identity.startswith("QnnInteg_")} == {
        "QnnInteg_CoreTest.Public",
        *("QnnInteg_Clip_IntegrationTest." + name for name in ("Match", "Drift", "Unpaired")),
    }


@pytest.mark.parametrize("mode", ["compare", "force", "generate"])
def test_legacy_runner_and_force_option_preserve_target_selection(provider, mode):
    build, env, log = provider
    env |= {"EXTRA_INTEGRATION": "1", "FAKE_MODE": "mixed" if mode == "compare" else "match"}
    results = []
    for legacy in (False, True):
        if log.exists():
            log.unlink()
        script = RUNNER.with_name("run_snapshot_accuracy.sh") if legacy else RUNNER
        options = []
        if mode == "force":
            options = ["--force-accuracy" if legacy else "--force-targets"]
        elif mode == "generate":
            options = ["--generate-goldens"]
        result = subprocess.run(
            ["bash", str(script), f"--build-dir={build}", *options],
            cwd=REPO,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        events = [json.loads(line) for line in log.read_text().splitlines()]
        assert len(events) == len(set(events))
        verdict = json.loads((build / "snapshot_accuracy_results/selection.json").read_text())
        assert (
            verdict["mode"] == {"compare": "compare", "force": "force_accuracy", "generate": "generate_goldens"}[mode]
        )
        results.append((events, verdict))
    assert results[0] == results[1]


def test_legacy_exporter_and_selector_cli_match_primary_entry_points(provider):
    build, env, _ = provider
    subprocess.run(["bash", str(RUNNER), f"--build-dir={build}"], cwd=REPO, env=env, capture_output=True, check=True)
    directory = build / "snapshot_accuracy_results"
    original = json.loads((directory / "selection.json").read_text())
    outputs = []
    for legacy in (False, True):
        exporter = "export_accuracy_routing.py" if legacy else "export_snapshot_routing.py"
        selector = "select_accuracy_from_routing.py" if legacy else "select_tests_from_routing.py"
        list_option = "--accuracy-list" if legacy else "--target-list"
        verdict = directory / f"compat-verdict-{legacy}.json"
        command = [
            sys.executable,
            str(REPO / "qcom/scripts/all" / exporter),
            f"--snapshot-json={directory / 'snapshot_results.json'}",
            f"--snapshot-list={directory / 'snapshot_tests.txt'}",
            f"{list_option}={directory / 'routing_accuracy_tests.txt'}",
            f"--manifest={Path(env['QNN_UT_SNAPSHOT_GOLDEN_DIR']) / 'manifest.json'}",
            f"--output={verdict}",
            f"--source-commit={original['producer']['source_commit_sha']}",
            "--qairt-version=2.52",
            "--ort-version=1.30",
            "--mode=compare",
            "--runner-exit=0",
            "--snapshot-exit=0",
            "--selection-complete",
        ]
        subprocess.run(command, cwd=REPO, env=env, capture_output=True, check=True)
        selected = directory / f"compat-filter-{legacy}.txt"
        subprocess.run(
            [
                sys.executable,
                str(REPO / "qcom/scripts/all" / selector),
                f"--verdict={verdict}",
                f"{list_option}={directory / 'routing_accuracy_tests.txt'}",
                f"--snapshot-list={directory / 'snapshot_tests.txt'}",
                "--routed-only",
                f"--output={selected}",
                f"--source-commit={original['producer']['source_commit_sha']}",
                "--qairt-version=2.52",
                "--ort-version=1.30",
            ],
            cwd=REPO,
            env=env,
            capture_output=True,
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                str(REPO / "qcom/scripts/all" / selector),
                "--check-accuracy-completeness" if legacy else "--check-graph-partners",
                f"--snapshot-list={directory / 'snapshot_tests.txt'}",
                f"{list_option}={directory / 'routing_accuracy_tests.txt'}",
            ],
            cwd=REPO,
            env=env,
            capture_output=True,
            check=True,
        )
        outputs.append((json.loads(verdict.read_text()), selected.read_text()))
    assert outputs[0] == outputs[1]


def test_new_and_legacy_junit_output_keys_reference_the_same_report(provider):
    build, env, _ = provider
    output = build / "github-output"
    subprocess.run(
        ["bash", str(RUNNER), f"--build-dir={build}"],
        cwd=REPO,
        env=env | {"GITHUB_OUTPUT": str(output)},
        capture_output=True,
        check=True,
    )
    paths = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert paths["target_junit_path"] == paths["accuracy_junit_path"]
    root = ET.parse(paths["target_junit_path"]).getroot()
    assert root.get("tests") == "5"
    assert root.get("skipped") == "3"
