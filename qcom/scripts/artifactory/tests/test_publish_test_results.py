# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import fnmatch
import hashlib
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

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
    # The CLI normally reconfigures the root logger; leave pytest's handlers intact.
    monkeypatch.setattr(module, "initialize_logging", lambda _name: None)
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
        assert metadata["qairt_version"] is None
        assert metadata["qairt_sdk_identity"] is None
        assert metadata["junit_reports"] == ["provider.results.xml"]


@pytest.mark.parametrize("manifest", [None, b"", b"version: ''\n", b"build_id: test-build\n", b"\xff\xff"])
def test_missing_sdk_version_keeps_failed_results_and_available_manifest_identity(
    publisher, tmp_path, monkeypatch, manifest
):
    results = tmp_path / "results"
    results.mkdir()
    if manifest is not None:
        (results / "qairt-sdk.yaml").write_bytes(manifest)
    # An unrelated SDK installed on the test machine must not supply provenance.
    sdk = tmp_path / "unrelated-sdk"
    sdk.mkdir()
    (sdk / "sdk.yaml").write_text("version: 9.99.0\n")
    monkeypatch.setenv("QAIRT_SDK_ROOT", str(sdk))
    output = tmp_path / "failed-results.zip"
    publisher.prepare_results(results, output, {"test_step_outcome": "failure"})
    with zipfile.ZipFile(output) as archive:
        metadata = json.loads(archive.read("metadata.json"))
        assert metadata["qairt_version"] is None
        assert metadata["qairt_sdk_identity"] == (
            {"schema": "qairt-sdk-manifest-v1", "sha256": hashlib.sha256(manifest).hexdigest()} if manifest else None
        )
        assert metadata["test_step_outcome"] == "failure"


@pytest.mark.parametrize(
    "target,config,multi_config",
    [
        ("linux-aarch64_manylinux_2_34", "Release", False),
        ("linux-x86_64_ubuntu_22_04-internal-symbols", "Release", False),
        ("windows-arm64", "Release", False),
        ("windows-arm64", "RelWithDebInfo", True),
    ],
)
def test_sdk_metadata_survives_archive_handoff(publisher, tmp_path, monkeypatch, target, config, multi_config):
    monkeypatch.syspath_prepend(str(REPO / "qcom/scripts/all"))
    archiver = importlib.import_module("archive_tests")

    producer = tmp_path / "producer"
    configured = producer / "build" / target / config
    binaries = configured / config if multi_config else configured
    binaries.mkdir(parents=True)
    (binaries / "onnxruntime_provider_test").write_text("test binary")
    manifest = b"version: '2.52.0'\nbuild_id: test-build\n"
    (configured / "qairt-sdk.yaml").write_bytes(manifest)
    if target.startswith("windows"):
        archiver.archive_windows(target, config, repo_root=producer)
    else:
        archiver.archive_linux(target, config, repo_root=producer)
    prefix = "" if config == "Release" else f"{config}-"
    archive_path = producer / "build" / f"onnxruntime-tests-{prefix}{target}"
    member = f"build/{target}/{config}/qairt-sdk.yaml"
    if target.startswith("windows"):
        with zipfile.ZipFile(str(archive_path) + ".zip") as archive:
            content = archive.read(member)
    else:
        with tarfile.open(str(archive_path) + ".tar.bz2", "r:bz2") as archive:
            assert archive.getnames().count(member) == 1
            content = archive.extractfile(member).read()
    consumer = tmp_path / "consumer"
    extracted = consumer / "build" / target / config
    extracted.mkdir(parents=True)
    (extracted / "qairt-sdk.yaml").write_bytes(content)
    results = extracted / config if multi_config else extracted
    results.mkdir(exist_ok=True)
    shutil.rmtree(producer)
    output = consumer / "test-results.zip"
    publisher.prepare_results(results, output, {"test_step_outcome": "success"})
    with zipfile.ZipFile(output) as archive:
        metadata = json.loads(archive.read("metadata.json"))
        assert metadata["qairt_version"] == "2.52.0"
        assert metadata["qairt_sdk_identity"] == {
            "schema": "qairt-sdk-manifest-v1",
            "sha256": hashlib.sha256(manifest).hexdigest(),
        }
        assert str(producer) not in archive.read("metadata.json").decode()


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


@pytest.mark.parametrize(
    "attempt,repository,upload_exit,tag_from_env",
    [
        ("1", "test-repository", 0, False),
        ("2", "test-repository", 0, True),
        ("2", "test-repository", 1, True),
        ("2", "", 0, True),
    ],
)
def test_cli_exposes_bundle_even_if_artifactory_upload_fails_or_is_unavailable(
    publisher, tmp_path, monkeypatch, capsys, attempt, repository, upload_exit, tag_from_env
):
    monkeypatch.setattr(publisher, "REPO_ROOT", tmp_path)
    results = tmp_path / "build/windows-arm64/Release"
    results.mkdir(parents=True)
    (results / "provider.results.xml").write_text('<testsuites tests="1" failures="1"/>')
    ctest_logs = results / "Testing/Temporary"
    ctest_logs.mkdir(parents=True)
    (ctest_logs / "LastTest.log").write_text("Provider process failed")
    manifest = b"version: 2.52.0\nbuild_id: test-build\n"
    (results / "qairt-sdk.yaml").write_bytes(manifest)
    github_output = tmp_path / "github-output"
    qa_tag = "nightly-2026-12-17-aaaaaaaaaa"
    env = {
        "BUILD_ARTIFACTORY_REPO": repository,
        "GITHUB_OUTPUT": str(github_output),
        "GITHUB_SHA": "a" * 40,
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_RUN_ID": "123",
        "GITHUB_RUN_ATTEMPT": attempt,
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_REPOSITORY": "example/repository",
        "QNN_UT_RUN_ACCURACY": "1",
        "QNN_QA_TAG": qa_tag if tag_from_env else "unused-qa-tag",
        "UNRELATED_SECRET": "must-not-be-recorded",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            *([] if tag_from_env else ["--qa-tag", qa_tag]),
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
    )
    bundle_name = f"windows-arm64-Release-py3.12-test-results-123-attempt{attempt}"
    output = tmp_path / "build/nightly-test-results" / f"{bundle_name}.zip"
    expected_outputs = {"bundle_name": bundle_name, "bundle_path": str(output)}

    def run_jf(args, *, cwd, check):
        assert output.is_file()
        assert dict(line.split("=", 1) for line in github_output.read_text().splitlines()) == expected_outputs
        if upload_exit:
            raise subprocess.CalledProcessError(upload_exit, args)

    # Intercept only the process launch; keep the real publisher and Artifactory URL construction.
    artifactory = importlib.import_module("artifactory")
    upload = Mock(side_effect=run_jf)
    monkeypatch.setattr(artifactory, "subprocess", SimpleNamespace(run=upload))
    if upload_exit:
        with pytest.raises(subprocess.CalledProcessError) as exc:
            publisher.main()
        assert exc.value.returncode == upload_exit
    else:
        publisher.main()
    if repository:
        upload.assert_called_once_with(
            args=["jf", "rt", "upload", output.name, f"{repository}/qa/{qa_tag}/test-results/{bundle_name}/"],
            cwd=output.parent,
            check=True,
        )
    else:
        upload.assert_not_called()
    if upload_exit or not repository:
        assert "::warning::" in capsys.readouterr().out

    assert dict(line.split("=", 1) for line in github_output.read_text().splitlines()) == expected_outputs
    with zipfile.ZipFile(output) as archive:
        assert archive.read("Testing/Temporary/LastTest.log") == b"Provider process failed"
        metadata_text = archive.read("metadata.json").decode()
        metadata = json.loads(metadata_text)
        assert metadata["run_url"].endswith(f"/runs/123/attempts/{attempt}")
        assert metadata["run_qnn_accuracy"] is True
        assert metadata["qa_tag"] == qa_tag
        assert metadata["test_step_outcome"] == "failure"
        assert metadata["qairt_version"] == "2.52.0"
        assert metadata["qairt_sdk_identity"]["sha256"] == hashlib.sha256(manifest).hexdigest()
        assert "must-not-be-recorded" not in metadata_text


@pytest.mark.parametrize("qa_tag", [None, "nightly-test\n"])
def test_publisher_rejects_invalid_or_missing_tag_from_environment(publisher, tmp_path, monkeypatch, capsys, qa_tag):
    output = tmp_path / "github-output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("BUILD_ARTIFACTORY_REPO", "")
    monkeypatch.setattr(publisher, "REPO_ROOT", tmp_path)
    if qa_tag is None:
        monkeypatch.delenv("QNN_QA_TAG", raising=False)
    else:
        monkeypatch.setenv("QNN_QA_TAG", qa_tag)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "--results-dir",
            str(tmp_path),
            "--target-os",
            "linux",
            "--target-arch",
            "x86_64_ubuntu_22_04",
            "--build-config",
            "Release",
            "--target-py-version",
            "3.12",
            "--test-outcome",
            "success",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        publisher.main()
    assert exc.value.code == 2
    assert "--qa-tag" in capsys.readouterr().err
    assert not output.exists()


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
        validation_id = "platform_validation" if job == "build" else "production_validation"
        outcome = f"steps.{validation_id}.outcome"
        steps = workflow["jobs"][job]["steps"]
        upload = next(step for step in steps if step.get("id") == "nightly_test_results")
        retain = next(
            step for step in steps if step.get("name") == "Retain Nightly Production Test Results in GitHub Actions"
        )
        validation = next(step for step in steps if step.get("id") == validation_id)
        for condition in (
            "!cancelled()",
            "inputs.publish_test_results",
            "inputs.nightly_build",
            "!inputs.qnn_internal_test_symbols",
            f"{outcome} == 'success'",
            f"{outcome} == 'failure'",
        ):
            assert condition in upload["if"]
        assert "BUILD_ARTIFACTORY_REPO" not in upload["if"]
        assert upload["env"]["QNN_QA_TAG"] == "${{ inputs.qa_tag }}"
        assert upload["env"]["NIGHTLY_TEST_OUTCOME"] == f"${{{{ {outcome} }}}}"
        assert '--test-outcome "${{ env.NIGHTLY_TEST_OUTCOME }}"' in upload["run"]
        assert "inputs.qa_tag" not in upload["run"]
        assert upload["continue-on-error"] and retain["continue-on-error"]
        assert validation.get("continue-on-error", False) is False
        assert steps.index(validation) < steps.index(upload) < steps.index(retain)
        assert "steps.nightly_test_results.outputs.bundle_path != ''" in retain["if"]
        assert retain["with"]["path"] == "${{ steps.nightly_test_results.outputs.bundle_path }}"
        assert retain["with"]["retention-days"] == 7
        if job == "build":
            for step in steps:
                if step.get("uses") == "./.github/actions/upload-ci-artifact":
                    assert steps.index(step) < steps.index(upload)


@pytest.fixture
def nightly_workflow():
    return yaml.safe_load((REPO / ".github/workflows/qualcomm-internal-build-and-test-single-os.yml").read_text())


def test_nightly_cleanup_follows_uploads_and_runs_on_failure(nightly_workflow):
    definition = nightly_workflow.get("on", nightly_workflow.get(True))
    assert definition["workflow_call"]["inputs"]["clean_nightly_outputs"]["default"] is False
    for job in ("build", "test"):
        steps = nightly_workflow["jobs"][job]["steps"]
        cleanup = next(step for step in steps if step.get("name") == "Clean Linux nightly production outputs")
        assert cleanup["if"].startswith("${{ always() &&")
        assert "inputs.clean_nightly_outputs" in cleanup["if"]
        assert "inputs.nightly_build" not in cleanup["if"]
        assert "!inputs.qnn_internal_test_symbols" in cleanup["if"]
        assert cleanup["continue-on-error"] is True
        for index, step in enumerate(steps):
            if step.get("uses", "").startswith(("actions/upload-artifact@", "./.github/actions/upload-ci-artifact")):
                assert index < steps.index(cleanup)


def test_scheduled_nightly_validation_is_independent_of_wheel_naming_and_reporting():
    workflows = REPO / ".github/workflows"
    scheduled = yaml.safe_load((workflows / "qualcomm-internal-release-nightly.yml").read_text())
    release = yaml.safe_load((workflows / "qualcomm-internal-release.yml").read_text())
    artifacts = yaml.safe_load((workflows / "qualcomm-internal-build-artifacts.yml").read_text())

    for workflow in (release, artifacts):
        for trigger in ("workflow_call", "workflow_dispatch"):
            inputs = workflow[True][trigger]["inputs"]
            assert inputs["nightly_build"]["default"] is True
            assert inputs["run_nightly_validation"]["default"] is False

    assert scheduled["jobs"]["publish-artifacts"]["with"]["run_nightly_validation"] is True
    assert (
        release["jobs"]["build-artifacts"]["with"]["run_nightly_validation"] == "${{ inputs.run_nightly_validation }}"
    )
    enabled = {
        name: job["with"]["clean_nightly_outputs"]
        for name, job in artifacts["jobs"].items()
        if "clean_nightly_outputs" in job.get("with", {})
    }
    assert enabled == {
        "build-linux-aarch64-manylinux_2_34": "${{ inputs.run_nightly_validation }}",
        "build-linux-x86_64-ubuntu-22-04": "${{ inputs.run_nightly_validation }}",
    }
    accuracy = {
        name: job["with"]["run_qnn_accuracy"]
        for name, job in artifacts["jobs"].items()
        if "run_qnn_accuracy" in job.get("with", {})
    }
    assert accuracy == {
        "build-linux-x86_64-ubuntu-22-04": "${{ inputs.run_nightly_validation }}",
        "build-windows": "${{ inputs.run_nightly_validation && matrix.target_arch == 'arm64' }}",
    }


@pytest.mark.skipif(sys.platform != "linux", reason="Linux cleanup uses Bash and POSIX paths")
@pytest.mark.parametrize(
    "arch,config,prefix,removed",
    [
        ("x86_64_ubuntu_22_04", "Release", "", True),
        ("aarch64_manylinux_2_34", "RelWithDebInfo", "RelWithDebInfo-", True),
        ("x86_64_ubuntu_22_04-internal-symbols", "Release", "", False),
        ("x86_64_ubuntu_22_04", "unexpected", "unexpected-", False),
    ],
)
def test_nightly_cleanup_only_removes_selected_local_outputs(nightly_workflow, tmp_path, arch, config, prefix, removed):
    cleanup = next(
        step
        for step in nightly_workflow["jobs"]["build"]["steps"]
        if step.get("name") == "Clean Linux nightly production outputs"
    )
    workspace = tmp_path / "workspace with spaces"
    build = workspace / "build"
    output = build / f"linux-{arch}"
    output.mkdir(parents=True)
    (output / "CTestTestfile.cmake").touch()
    archive = build / f"onnxruntime-tests-{prefix}linux-{arch}.tar.bz2"
    archive.touch()
    other = build / "linux-aarch64_manylinux_2_34-internal-symbols"
    other.mkdir()

    result = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", cleanup["run"]],
        env={**os.environ, "GITHUB_WORKSPACE": str(workspace), "BUILD_DIR_ARCH": arch, "BUILD_CONFIG_DIR": config},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == (0 if removed else 1), result.stdout + result.stderr
    assert output.exists() is not removed
    assert archive.exists() is not removed
    assert other.is_dir()


@pytest.mark.parametrize(
    "requested_tag,valid",
    [("nightly-custom_tag.1", True), ("", True), ("not a tag", False), ("nightly-custom-tag\n", False)],
)
def test_release_validates_qa_tag_before_sharing_with_tests_and_artifacts(tmp_path, requested_tag, valid):
    release = yaml.safe_load((REPO / ".github/workflows/qualcomm-internal-release.yml").read_text())
    jobs = release["jobs"]
    setup = next(step for step in jobs["setup"]["steps"] if step.get("id") == "tag")
    interpreter, *args = shlex.split(setup["run"])
    assert interpreter == "python3"
    output = tmp_path / "outputs"
    env = dict(os.environ, REQUESTED_QA_TAG=requested_tag, GITHUB_SHA="a" * 40, GITHUB_OUTPUT=str(output))
    result = subprocess.run([sys.executable, *args], cwd=REPO, env=env, capture_output=True, text=True, check=False)
    assert jobs["build-artifacts"]["needs"] == "setup"
    if not valid:
        assert result.returncode == 1
        assert "Invalid qa_tag" in result.stderr
        assert not output.exists()
        return
    assert result.returncode == 0, result.stderr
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


def test_release_controls_nightly_reports_independently_from_qa_build_artifacts():
    workflows = REPO / ".github/workflows"
    release = yaml.safe_load((workflows / "qualcomm-internal-release.yml").read_text())
    artifacts = yaml.safe_load((workflows / "qualcomm-internal-build-artifacts.yml").read_text())
    release_inputs = release[True]["workflow_dispatch"]["inputs"]
    artifacts_inputs = artifacts[True]["workflow_call"]["inputs"]
    assert release_inputs["skip_publish_qa"]["default"] is True
    assert release_inputs["publish_test_results"]["default"] is True
    assert artifacts_inputs["publish_test_results"]["default"] is False

    release_jobs = release["jobs"]
    qa_upload = next(
        step
        for step in release_jobs["publish-qa-artifacts"]["steps"]
        if step.get("name") == "Upload Artifacts to QA Artifactory"
    )
    assert qa_upload["if"] == "${{ !inputs.skip_publish_qa }}"
    assert release_jobs["build-artifacts"]["with"]["publish_test_results"] == "${{ inputs.publish_test_results }}"
    report_matrices = {
        name: job for name, job in artifacts["jobs"].items() if "publish_test_results" in job.get("with", {})
    }
    assert set(report_matrices) == {
        "build-linux-aarch64-manylinux_2_34",
        "build-linux-x86_64-ubuntu-22-04",
        "build-windows",
    }
    for job in report_matrices.values():
        assert job["with"]["publish_test_results"] == "${{ inputs.publish_test_results }}"
        assert job["strategy"]["fail-fast"] == "${{ !(inputs.nightly_build && inputs.publish_test_results) }}"
        assert job.get("continue-on-error", False) is False
