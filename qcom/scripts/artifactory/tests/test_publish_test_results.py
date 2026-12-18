# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import fnmatch
import importlib.util
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[4]
SCRIPT = REPO / "qcom/scripts/artifactory/publish_test_results.py"


@pytest.fixture
def publisher(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("publish_test_results", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_failed_run_keeps_incomplete_xml_and_ctest_log(publisher, tmp_path):
    results = tmp_path / "results"
    logs = results / "Testing/Temporary"
    logs.mkdir(parents=True)
    partial = '<testsuites><testsuite name="QnnAcc_Tile_AccuracyTest">'
    (results / "provider.results.xml").write_text(partial)
    (logs / "LastTest.log").write_text("Provider process crashed")
    (results / "unrelated.whl").write_text("Do not publish build artifacts")
    output = tmp_path / "evidence.zip"
    publisher.prepare_results(results, output, {"test_step_outcome": "failure"})
    with zipfile.ZipFile(output) as archive:
        assert archive.read("provider.results.xml").decode() == partial
        assert archive.read("Testing/Temporary/LastTest.log").decode() == "Provider process crashed"
        assert "unrelated.whl" not in archive.namelist()
        metadata = json.loads(archive.read("metadata.json"))
        assert metadata["test_step_outcome"] == "failure"
        assert metadata["junit_reports"] == ["provider.results.xml"]


def test_early_failure_without_reports_does_not_reuse_old_bundle(publisher, tmp_path):
    output = tmp_path / "evidence.zip"
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr("old.results.xml", "stale pass")
    publisher.prepare_results(tmp_path / "missing-results", output, {"test_step_outcome": "failure"})
    with zipfile.ZipFile(output) as archive:
        assert archive.namelist() == ["metadata.json"]
        metadata = json.loads(archive.read("metadata.json"))
        assert metadata["junit_reports"] == []
        assert metadata["test_step_outcome"] == "failure"


@pytest.mark.parametrize("attempt", ["1", "2"])
def test_cli_publishes_unique_attempt_and_safe_metadata(tmp_path, attempt):
    # Exercise the real publisher and CI destination with a local JFrog stub.
    checkout = tmp_path / "checkout"
    scripts = checkout / "qcom/scripts/artifactory"
    scripts.mkdir(parents=True)
    for name in ("publish_test_results.py", "publish_qa.py", "artifactory.py"):
        (scripts / name).write_bytes((SCRIPT.parent / name).read_bytes())
    results = checkout / "build/windows-arm64/Release"
    results.mkdir(parents=True)
    (results / "provider.results.xml").write_text('<testsuites tests="1" failures="1"/>')
    commands = tmp_path / "commands.json"
    jf = tmp_path / "jf"
    jf.write_text(
        f"#!{sys.executable}\nimport json, sys\nfrom pathlib import Path\nPath({str(commands)!r}).write_text(json.dumps(sys.argv[1:]))\n"
    )
    jf.chmod(0o755)
    env = {
        **os.environ,
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "BUILD_ARTIFACTORY_REPO": "test-repository",
        "GITHUB_SHA": "a" * 40,
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_ACTOR": "test-user",
        "GITHUB_RUN_ID": "123",
        "GITHUB_RUN_ATTEMPT": attempt,
        "GITHUB_EVENT_NAME": "schedule",
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_REPOSITORY": "example/repository",
        "QNN_UT_RUN_ACCURACY": "1",
        "UNRELATED_SECRET": "must-not-be-recorded",
    }
    subprocess.run(
        [
            sys.executable,
            str(scripts / SCRIPT.name),
            "--qa-tag",
            "nightly-2026-12-17-aaaaaaaaaa",
            "--results-dir",
            str(results),
            "--target-os",
            "windows",
            "--target-arch",
            "arm64",
            "--build-config",
            "Release",
            "--target-py-version",
            "3.12",
            "--test-outcome",
            "failure",
        ],
        env=env,
        check=True,
        capture_output=True,
    )
    command = json.loads(commands.read_text())
    assert command[:2] == ["rt", "upload"]
    assert f"-test-results-123-attempt{attempt}/" in command[-1]
    assert "/qa/nightly-2026-12-17-aaaaaaaaaa/test-results/" in command[-1]
    output = next((checkout / "build/nightly-test-results").glob("*.zip"))
    with zipfile.ZipFile(output) as archive:
        metadata_text = archive.read("metadata.json").decode()
        metadata = json.loads(metadata_text)
        assert metadata["run_url"].endswith(f"/runs/123/attempts/{attempt}")
        assert metadata["run_qnn_accuracy"] is True
        assert metadata["qa_tag"] == "nightly-2026-12-17-aaaaaaaaaa"
        assert metadata["test_step_outcome"] == "failure"
        assert "must-not-be-recorded" not in metadata_text


def test_results_use_existing_sixty_day_qa_retention():
    path = "qa/nightly-2026-12-17-aaaaaaaaaa/test-results/windows-arm64-Release-py3.12-test-results-123-attempt1"
    specs = REPO / "qcom/scripts/artifactory/aql"
    ci = json.loads((specs / "expired_ci_artifacts.json").read_text())["files"][0]["aql"]["items.find"]["$and"]
    ci_pattern = next(item["path"]["$match"] for item in ci if "path" in item and "$match" in item["path"])
    assert not fnmatch.fnmatchcase(path, ci_pattern)
    archive = json.loads((specs / "expired_qa_artifacts.json").read_text())["files"][0]["aql"]["items.find"]["$and"][0]
    assert fnmatch.fnmatchcase(path, archive["path"]["$match"])
    assert archive["created"]["$before"] == "60d"


def test_workflow_publication_requires_explicit_nightly_opt_in():
    workflow = yaml.safe_load((REPO / ".github/workflows/qualcomm-internal-build-and-test-single-os.yml").read_text())
    definition = workflow.get("on", workflow.get(True))
    assert definition["workflow_call"]["inputs"]["publish_test_results"]["default"] is False
    for job in ("build", "test"):
        steps = workflow["jobs"][job]["steps"]
        upload = next(
            step for step in steps if step.get("name") == "Upload Nightly Production Test Results to Artifactory"
        )
        for condition in (
            "always()",
            "inputs.publish_test_results",
            "inputs.nightly_build",
            "!inputs.qnn_internal_test_symbols",
            "steps.platform_validation.outcome == 'failure'",
        ):
            assert condition in upload["if"]
        assert any(step.get("id") == "platform_validation" for step in steps)


@pytest.mark.parametrize("requested_tag", ["nightly-custom-tag", ""])
def test_release_shares_one_qa_tag_with_tests_and_artifacts(tmp_path, requested_tag):
    release = yaml.safe_load((REPO / ".github/workflows/qualcomm-internal-release.yml").read_text())
    jobs = release["jobs"]
    setup = jobs["setup"]["steps"][0]
    output = tmp_path / "outputs"
    env = dict(os.environ, REQUESTED_QA_TAG=requested_tag, GITHUB_SHA="a" * 40, GITHUB_OUTPUT=str(output))
    subprocess.run(["bash", "-c", setup["run"]], env=env, check=True)
    tag = output.read_text().strip().removeprefix("qa_tag=")
    if requested_tag:
        assert tag == requested_tag
    else:
        assert tag.startswith("nightly-") and tag.endswith("-aaaaaaaaaa")
    assert jobs["build-artifacts"]["with"]["qa_tag"] == "${{ needs.setup.outputs.qa_tag }}"
    assert "setup" in jobs["publish-qa-artifacts"]["needs"]
    qa_tag_step = next(step for step in jobs["publish-qa-artifacts"]["steps"] if step.get("name") == "Set QA Build Tag")
    assert qa_tag_step["env"]["SHARED_QA_TAG"] == "${{ needs.setup.outputs.qa_tag }}"
    artifacts = yaml.safe_load((REPO / ".github/workflows/qualcomm-internal-build-artifacts.yml").read_text())
    for name in ("build-linux-aarch64-manylinux_2_34", "build-linux-x86_64-ubuntu-22-04", "build-windows"):
        caller = artifacts["jobs"][name]["with"]
        assert caller["qa_tag"] == "${{ inputs.qa_tag }}"
        assert "inputs.qa_tag != ''" in caller["publish_test_results"]
