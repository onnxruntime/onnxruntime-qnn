# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import ast
import re
import tarfile
from pathlib import Path

import pytest
import yaml
from archive_tests import archive_linux

REPO = Path(__file__).resolve().parents[4]


def test_linux_validation_has_archive_dependency_and_post_test_cleanup():
    workflow = yaml.safe_load((REPO / ".github/workflows/qualcomm-internal-build-and-test-single-os.yml").read_text())
    build = workflow["jobs"]["build"]
    test = workflow["jobs"]["test"]
    assert test["needs"] == ["build"]
    assert "inputs.target_os == 'linux' && inputs.qnn_internal_test_symbols" in test["if"]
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


@pytest.mark.parametrize(
    "target_os,target_arch,symbols,same_runner,upload_archive,prefix,owner,publish,cleanup",
    [
        ("linux", "x86_64", True, True, False, "build", "build", False, False),
        ("linux", "x86_64", False, True, False, "build", "build", False, False),
        ("linux", "x86_64_ubuntu_22_04", True, True, False, "archive", "test", True, True),
        ("linux", "x86_64_ubuntu_22_04", True, False, False, "archive", "test", True, True),
        ("linux", "aarch64_manylinux_2_34", True, True, False, "archive", "test", True, True),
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
    for name in ("Publish Test Report", "Upload Test Results"):
        report = next(step for step in build["steps"] if step.get("name") == name)
        assert _evaluate_condition(report["if"], context) is (owner == "build")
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


def test_linux_archive_carries_configured_version_evidence(tmp_path):
    target = "linux-x86_64_ubuntu_22_04-internal-symbols"
    release = tmp_path / "build" / target / "Release"
    version = release / "_deps/ort_core-src/VERSION_NUMBER"
    version.parent.mkdir(parents=True)
    version.write_text("1.30.0\n")
    (release / "CMakeCache.txt").write_text("onnxruntime_QNN_HOME:PATH=/container/sdk\n")
    (release / "qairt-sdk.yaml").write_text("version: 2.53.0\n")
    (release / "unrelated.txt").write_text("omit")
    archive_linux(target, repo_root=tmp_path)
    with tarfile.open(tmp_path / "build" / f"onnxruntime-tests-{target}.tar.bz2") as archive:
        for item in (version, release / "CMakeCache.txt", release / "qairt-sdk.yaml"):
            assert archive.extractfile(str(item.relative_to(tmp_path))).read() == item.read_bytes()
        assert str((release / "unrelated.txt").relative_to(tmp_path)) not in archive.getnames()
