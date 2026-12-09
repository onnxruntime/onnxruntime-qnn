# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Exercise standalone package builds and SDK identity publication without ORT."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from qairt_sdk_identity import sdk_identity

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "qcom/scripts/linux/build_custom_op_packages.sh"


@pytest.fixture
def package_repo(tmp_path):
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    linux = tmp_path / "qcom/scripts/linux"
    linux.mkdir(parents=True)
    shutil.copy2(ROOT / "qcom/scripts/linux/common.sh", linux / "common.sh")
    (linux / "tools.sh").write_text(
        'source "${REPO_ROOT}/qcom/scripts/linux/common.sh"\n'
        'get_tools_dir() { echo "${REPO_ROOT}/tools"; }\n'
        'get_qairt_contentdir() { echo "${REPO_ROOT}/sdk"; }\n'
        "get_cmake_bindir() { get_tools_dir; }\n"
        "get_ninja_bindir() { get_tools_dir; }\n"
        "get_llvm_contentdir() { get_tools_dir; }\n"
        "get_hexagon_sdk_contentdir() { get_tools_dir; }\n"
    )
    all_scripts = tmp_path / "qcom/scripts/all"
    all_scripts.mkdir()
    for name in ("qairt_sdk_identity.py", "prepare_custom_op.py", "custom_op_targets.py", "custom_op_targets.json"):
        shutil.copy2(ROOT / "qcom/scripts/all" / name, all_scripts / name)
    shutil.copytree(ROOT / "qcom/scripts/all/custom_op", all_scripts / "custom_op")
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    (sdk / "sdk.yaml").write_text("version: fixture\nbuild_id: first\n")
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "python").symlink_to(sys.executable)
    cmake = tools / "cmake"
    cmake.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\nfrom pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "with Path('cmake-calls.jsonl').open('a') as log: log.write(json.dumps(args) + '\\n')\n"
        "build = Path(args[args.index('--build') + 1] if '--build' in args else args[args.index('-B') + 1])\n"
        "if '--build' in args:\n"
        "    assert args[args.index('--target') + 1] == 'QnnUDO_MyAdd_HTP'\n"
        "    if os.environ.get('FAIL_PACKAGE_BUILD') == '1': sys.exit(23)\n"
        "    package = build / 'custom_op/op_packages/htp'\n"
        "    for subdir in ('', 'hexagon-v73', 'hexagon-v75', 'hexagon-v79', 'hexagon-v81'):\n"
        "        directory = package / subdir\n        directory.mkdir(parents=True, exist_ok=True)\n"
        "        (directory / 'libQnnMyAddOpPackage.so').write_text('built package')\n"
        "else:\n    build.mkdir(parents=True, exist_ok=True)\n"
        "    (build / 'build.ninja').write_text('package target only')\n"
    )
    cmake.chmod(0o755)
    return tmp_path


def run_packages(repo, fail=False, sdk_path=None):
    return subprocess.run(
        ["bash", str(SCRIPT), "Release", *([sdk_path] if sdk_path is not None else [])],
        cwd=repo,
        env=os.environ | {"PATH": f"{repo / 'tools'}:{os.environ['PATH']}", "FAIL_PACKAGE_BUILD": "1" if fail else "0"},
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def test_standalone_package_outputs_and_incremental_reuse(package_repo):
    repo = package_repo
    result = run_packages(repo)
    assert result.returncode == 0, result.stderr
    build = repo / "build/custom-op-packages/Release"
    assert json.loads((build / "custom_op/sdk-identity.json").read_text()) == sdk_identity(repo / "sdk")
    assert len(list((build / "custom_op/op_packages").rglob("*.so"))) == 5
    assert (build / "custom_op/targets/81.txt").read_text() == "81:87:8\n"
    marker = build / "preserve-on-reuse"
    marker.touch()
    assert run_packages(repo, sdk_path="sdk").returncode == 0
    assert marker.exists()
    assert not (repo / "build/linux-x86_64").exists()
    calls = [json.loads(line) for line in (repo / "cmake-calls.jsonl").read_text().splitlines()]
    assert calls[0][calls[0].index("-S") + 1] == str(repo / "cmake/qnn_custom_op")
    assert len(calls) == 4
    assert f"-Donnxruntime_QNN_HOME={repo / 'sdk'}" in calls[2]


@pytest.mark.parametrize("changed_sdk", [False, True])
def test_failed_package_build_invalidates_identity_and_can_retry(package_repo, changed_sdk):
    repo = package_repo
    assert run_packages(repo).returncode == 0
    build = repo / "build/custom-op-packages/Release"
    stamp = build.parent / "qairt-sdk-identity-Release.json"
    marker = build / "old-output"
    marker.touch()
    if changed_sdk:
        (repo / "sdk/sdk.yaml").write_text("version: fixture\nbuild_id: replacement\n")
    result = run_packages(repo, fail=True)
    assert result.returncode == 23, result.stderr
    assert not stamp.exists()
    assert marker.exists() == (not changed_sdk)
    assert run_packages(repo).returncode == 0
    assert not marker.exists()
    assert json.loads(stamp.read_text()) == sdk_identity(repo / "sdk")
