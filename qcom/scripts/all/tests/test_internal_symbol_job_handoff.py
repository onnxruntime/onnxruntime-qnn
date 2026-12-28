# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import ast
import json
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest
import yaml
from archive_tests import archive_linux
from custom_op.prepare_custom_op import prepare
from qairt_sdk_identity import sdk_identity

REPO = Path(__file__).resolve().parents[4]


def test_linux_validation_has_archive_dependency_and_post_test_cleanup():
    workflow = yaml.safe_load((REPO / ".github/workflows/qualcomm-internal-build-and-test-single-os.yml").read_text())
    build = workflow["jobs"]["build"]
    test = workflow["jobs"]["test"]
    assert test["needs"] == ["build"]
    callers = yaml.safe_load((REPO / ".github/workflows/qualcomm-internal-build-and-test.yml").read_text())["jobs"]
    for lane in ("build-and-test-linux-x86_64-ubuntu-22-04", "build-and-test-linux-arm64"):
        assert callers[lane]["with"]["build_test_same_runner"] is False
    build_ids = {s.get("id") for s in build["steps"]}
    assert "linux_snapshot_routing" not in build_ids
    test_ids = {s.get("id") for s in test["steps"]}
    assert {"platform_validation", "linux_snapshot_routing"} <= test_ids
    names = [s.get("name", "") for s in test["steps"]]
    assert names.index("Download Linux internal-symbol test inputs") < names.index(
        "Extract Linux internal-symbol test inputs"
    )
    assert names.index("Extract Linux internal-symbol test inputs") < names.index(
        "Prepare aligned goldens for Linux snapshot routing"
    )
    assert names.index("Upload Test Results") < names.index("Clean Linux internal-symbol test outputs")
    action = next(s for s in build["steps"] if s.get("uses") == "./.github/actions/internal-symbol-test-inputs")
    assert build["steps"].index(action) > next(
        i for i, s in enumerate(build["steps"]) if s.get("name") == "Upload Wheel to Artifactory"
    )
    assert "job.status == 'success'" in action["with"]["publish"]
    assert next(s for s in test["steps"] if s.get("name") == "Upload Test Results")["with"]["overwrite"] is True


def _evaluate_condition(expression, context):
    source = expression.removeprefix("${{").removesuffix("}}")
    source = re.sub(r"!(?!=)", "not ", source).replace("&&", " and ").replace("||", " or ").strip()

    def evaluate(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return context[node.id]
        if isinstance(node, ast.Attribute):
            return evaluate(node.value)[node.attr]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not evaluate(node.operand)
        if isinstance(node, ast.BoolOp):
            value = evaluate(node.values[0])
            for child in node.values[1:]:
                if (isinstance(node.op, ast.And) and not value) or (isinstance(node.op, ast.Or) and value):
                    return value
                value = evaluate(child)
            return value
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            left, right = evaluate(node.left), evaluate(node.comparators[0])
            if isinstance(node.ops[0], ast.Eq):
                return left == right
            if isinstance(node.ops[0], ast.NotEq):
                return left != right
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "always":
            assert not node.args and not node.keywords
            return True
        raise AssertionError(f"Unsupported workflow expression: {ast.dump(node)}")

    return evaluate(ast.parse(source, mode="eval").body)


@pytest.fixture
def workflow():
    return yaml.safe_load((REPO / ".github/workflows/qualcomm-internal-build-and-test-single-os.yml").read_text())


@pytest.mark.parametrize("target_arch", ["x86_64_ubuntu_22_04", "aarch64_manylinux_2_34"])
@pytest.mark.parametrize("run_tests", [True, False], ids=["test", "build-only"])
def test_manual_same_runner_rejected_only_when_internal_symbol_tests_are_requested(workflow, target_arch, run_tests):
    steps = workflow["jobs"]["build"]["steps"]
    validation = next(step for step in steps if step.get("name") == "Validate Linux internal-symbol test runner")
    assert steps.index(validation) < next(
        i for i, step in enumerate(steps) if step.get("name") == "Initialize submodules"
    )
    inputs = workflow[True]["workflow_dispatch"]["inputs"]
    context = {
        "inputs": {
            "target_os": "linux",
            "target_arch": target_arch,
            "qnn_internal_test_symbols": True,
            "build_test_same_runner": inputs["build_test_same_runner"]["default"],
            "run_tests": run_tests,
        }
    }
    assert _evaluate_condition(validation["if"], context) is run_tests
    if run_tests:
        result = subprocess.run(["bash", "-c", validation["run"]], capture_output=True, check=False, text=True)
        assert result.returncode == 1
        assert "build_test_same_runner: false" in result.stdout


@pytest.mark.parametrize(
    "target_os,target_arch,symbols,same_runner,upload_archive,prefix,owner,publish,cleanup",
    [
        ("linux", "x86_64", True, True, False, "build", "build", False, False),
        ("linux", "x86_64", False, True, False, "build", "build", False, False),
        ("linux", "x86_64_ubuntu_22_04", True, False, False, "archive", "test", True, True),
        ("linux", "aarch64_manylinux_2_34", True, False, True, "archive", "test", True, True),
        ("linux", "x86_64_ubuntu_22_04", False, True, True, "archive", "build", False, False),
        ("windows", "arm64", True, False, False, "archive", "test", True, False),
        ("windows", "x86_64", True, True, False, "build", "build", False, False),
    ],
)
def test_supported_targets_keep_available_tasks(
    workflow, target_os, target_arch, symbols, same_runner, upload_archive, prefix, owner, publish, cleanup
):
    context = {
        "inputs": {
            "target_os": target_os,
            "target_arch": target_arch,
            "qnn_internal_test_symbols": symbols,
            "build_test_same_runner": same_runner,
            "upload_test_archive": upload_archive,
            "has_code_changes": True,
            "run_tests": True,
        },
        "true": True,
        "job": {"status": "success"},
        "github": {"event": {"pull_request": {"head": {"repo": {"fork": False}}}}},
    }
    build = workflow["jobs"]["build"]
    test = workflow["jobs"]["test"]
    validation = next(
        step for step in build["steps"] if step.get("name") == "Validate Linux internal-symbol test runner"
    )
    assert not _evaluate_condition(validation["if"], context)
    build_step = next(step for step in build["steps"] if step.get("name", "").startswith("Build "))
    selector = next(expr for expr in re.findall(r"\$\{\{.*?\}\}", build_step["run"]) if "'archive'" in expr)
    selected_prefix = _evaluate_condition(selector, context)
    assert selected_prefix == prefix
    suffix = "_internal_symbols" if symbols else ""
    tasks = {
        node.name
        for node in ast.walk(ast.parse((REPO / "qcom/build_and_test.py").read_text()))
        if isinstance(node, ast.FunctionDef)
    }
    assert f"{selected_prefix}_ort_{target_os}_{target_arch}{suffix}" in tasks
    baseline = next(step for step in build["steps"] if step.get("id") == "platform_validation")
    assert _evaluate_condition(baseline["if"], context) is (owner == "build")
    assert _evaluate_condition(test["if"], context) is (owner == "test")
    archive_versions = _evaluate_condition(test["env"]["QNN_TEST_INPUTS_FROM_ARCHIVE"], context)
    assert archive_versions == ("1" if target_os == "linux" and symbols and owner == "test" else "0")
    for outcome in ("success", "failure", "skipped") if owner == "build" else ("skipped",):
        context["steps"] = {"platform_validation": {"outcome": outcome}}
        for name in ("Publish Test Report", "Upload Test Results"):
            report = next(step for step in build["steps"] if step.get("name") == name)
            assert _evaluate_condition(report["if"], context) is (outcome != "skipped")
    action = next(
        step for step in build["steps"] if step.get("uses") == "./.github/actions/internal-symbol-test-inputs"
    )
    action_runs = _evaluate_condition(action["if"], context)
    assert bool(action_runs and _evaluate_condition(action["with"]["publish"], context)) is publish
    action_definition = yaml.safe_load((REPO / ".github/actions/internal-symbol-test-inputs/action.yml").read_text())
    clean = next(step for step in action_definition["runs"]["steps"] if step["name"] == "Clean Linux producer outputs")
    assert bool(action_runs and _evaluate_condition(clean["if"], context)) is cleanup
    if owner == "test" and target_os == "linux" and symbols:
        for name in ("Download Linux internal-symbol test inputs", "Extract Linux internal-symbol test inputs"):
            step = next(step for step in test["steps"] if step.get("name") == name)
            assert _evaluate_condition(step["if"], context)
        assert f"extract_ort_linux_{target_arch}_internal_symbols" in tasks


def test_pack_upload_cleanup_order_and_rerun_retention():
    action = yaml.safe_load((REPO / ".github/actions/internal-symbol-test-inputs/action.yml").read_text())
    steps = action["runs"]["steps"]
    assert [s["name"] for s in steps] == [
        "Upload internal-symbol test inputs",
        "Clean Linux producer outputs",
    ]
    assert steps[0]["with"]["retention-days"] == 7
    assert "always()" in steps[1]["if"]
    assert steps[1]["continue-on-error"]


@pytest.mark.parametrize(
    "target", ["linux-x86_64_ubuntu_22_04-internal-symbols", "linux-aarch64_manylinux_2_34-internal-symbols"]
)
@pytest.mark.parametrize("config", ["Release", "Debug", "RelWithDebInfo"])
@pytest.mark.parametrize("prebuilt", [False, True])
def test_linux_archive_carries_configured_version_evidence(tmp_path, target, config, prebuilt):
    repo = tmp_path / "producer"
    release = repo / "build" / target / config
    version = release / "_deps/ort_core-src/VERSION_NUMBER"
    version.parent.mkdir(parents=True)
    version.write_text("1.30.0\n")
    if prebuilt:
        (release.parent / f"ort-build-identity-{config}.txt").write_text(json.dumps({"sdk": {"version": "1.29.0"}}))
    (release / "CMakeCache.txt").write_text("onnxruntime_QNN_HOME:PATH=/container/sdk\n")
    (release / "qairt-sdk.yaml").write_text("version: 2.53.0\n")
    (release / "unrelated.txt").write_text("omit")
    archive_linux(target, config, repo_root=repo)
    prefix = "" if config == "Release" else f"{config}-"
    archive_path = repo / "build" / f"onnxruntime-tests-{prefix}{target}.tar.bz2"
    consumer = tmp_path / "consumer"
    consumer.mkdir()
    shutil.rmtree(release.parent)
    with tarfile.open(archive_path) as archive:
        archive.extractall(consumer, filter="data")
    extracted = consumer / "build" / target / config
    assert (extracted / "qairt-sdk.yaml").read_text() == "version: 2.53.0\n"
    version_name = "ort-runtime-version.txt" if prebuilt else "ort-source-version.txt"
    assert (extracted / version_name).read_text() == ("1.29.0" if prebuilt else "1.30.0")
    other_version = "ort-source-version.txt" if prebuilt else "ort-runtime-version.txt"
    assert not (extracted / other_version).exists()
    assert not (extracted / "CMakeCache.txt").exists()
    assert not (extracted / "_deps/ort_core-src/VERSION_NUMBER").exists()
    assert not (extracted / "unrelated.txt").exists()


@pytest.fixture
def custom_op_producer(tmp_path):
    repo = tmp_path / "producer"
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    (sdk / "sdk.yaml").write_text("version: fixture\nbuild_id: producer\n")
    targets = REPO / "qcom/scripts/all/custom_op/custom_op_targets.json"
    return repo, sdk, targets


def _prepare_custom_op_producer(repo, sdk, targets, config):
    target = "linux-x86_64_ubuntu_22_04-internal-symbols"
    build = repo / "build" / target / config
    packages = build / "custom_op/op_packages/htp"
    for subdir in ["", *[f"hexagon-v{arch}" for arch in json.loads(targets.read_text())]]:
        directory = packages / subdir
        directory.mkdir(parents=True)
        (directory / "libQnnMyAddOpPackage.so").write_text("built fixture library")
    (build / "custom_op_policy.txt").write_text("ON\n")
    stamp = build.parent / f"qairt-sdk-identity-{config}.json"
    stamp.write_text(json.dumps(sdk_identity(sdk)))
    prepare(build, targets, sdk)
    return target, build, stamp


@pytest.mark.parametrize("config", ["Release", "Debug", "RelWithDebInfo"])
@pytest.mark.parametrize("different_sdk", [False, True])
def test_clean_archive_consumer_prepares_custom_op_and_rejects_sdk_mismatch(
    custom_op_producer, tmp_path, config, different_sdk
):
    repo, sdk, targets = custom_op_producer
    target, build, stamp = _prepare_custom_op_producer(repo, sdk, targets, config)
    archive_linux(target, config, repo_root=repo)
    prefix = "" if config == "Release" else f"{config}-"
    archive_path = repo / "build" / f"onnxruntime-tests-{prefix}{target}.tar.bz2"
    consumer = tmp_path / "consumer"
    consumer.mkdir()
    relative_build = build.relative_to(repo)
    relative_stamp = stamp.relative_to(repo)
    # Remove all original build state before consuming only the retained archive.
    shutil.rmtree(build.parent)
    with tarfile.open(archive_path) as archive:
        archive.extractall(consumer, filter="data")
    extracted_build = consumer / relative_build
    assert json.loads((consumer / relative_stamp).read_text()) == sdk_identity(sdk)
    if different_sdk:
        (sdk / "sdk.yaml").write_text("version: fixture\nbuild_id: other\n")
        with pytest.raises(ValueError, match="same QAIRT SDK build identity"):
            prepare(extracted_build, targets, sdk)
    else:
        prepare(extracted_build, targets, sdk)
        assert json.loads((extracted_build / "custom_op/sdk-identity.json").read_text()) == sdk_identity(sdk)
        assert (extracted_build / "custom_op/run_custom_op_tests.sh").is_file()


@pytest.mark.parametrize("invalid_stamp", ["missing", "mismatch"])
def test_archive_rejects_uncertified_custom_op_identity(custom_op_producer, invalid_stamp):
    repo, sdk, targets = custom_op_producer
    target, _, stamp = _prepare_custom_op_producer(repo, sdk, targets, "Release")
    if invalid_stamp == "missing":
        stamp.unlink()
    else:
        stamp.write_text("{}")
    with pytest.raises(ValueError, match="SDK identity"):
        archive_linux(target, repo_root=repo)
