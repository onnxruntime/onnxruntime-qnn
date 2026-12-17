# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import subprocess
import tarfile
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "prepare_test_package.sh"


@pytest.mark.parametrize("complete", [True, False])
def test_qa_repack_preserves_fixture_and_materializes_libraries(tmp_path, complete):
    binary = tmp_path / "source/build/Release"
    binary.mkdir(parents=True)
    for name in (
        "ep_weight_sharing_ctx_gen",
        "libonnxruntime_providers_qnn.so",
        "libonnxruntime_providers_shared.so",
        "onnxruntime_perf_test",
        "onnxruntime_plugin_ep_onnx_test",
        "onnxruntime_provider_test",
        "libonnxruntime.so.1",
        "libQnnHtp.so",
    ):
        (binary / name).write_text(name)
    (binary / "libonnxruntime.so").symlink_to("libonnxruntime.so.1")
    (binary / "custom_op_policy.txt").write_text("ON\n")
    if complete:
        for name in (
            "run_custom_op_tests.sh",
            "sdk-identity.json",
            "targets.json",
            "README.md",
            "targets/73.txt",
            "op_packages/htp/hexagon-v73/package.so",
        ):
            path = binary / "custom_op" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
    archives = tmp_path / "archives"
    archives.mkdir()
    with tarfile.open(archives / "tests-linux-x86_64-ubuntu.tar", "w") as archive:
        archive.add(binary, arcname="build/Release")
    result = subprocess.run(
        ["bash", str(SCRIPT), str(archives), str(tmp_path / "output"), "test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode == 0) == complete, result.stdout + result.stderr
    if complete:
        with zipfile.ZipFile(tmp_path / "output/test_package/onnxruntime-qnn-test-test_package.zip") as package:
            assert package.read("linux-x86_64/libonnxruntime.so") == b"libonnxruntime.so.1"
            assert package.read("linux-x86_64/libQnnHtp.so") == b"libQnnHtp.so"
            assert package.read("linux-x86_64/custom_op/targets/73.txt") == b"targets/73.txt"
            assert not any("/contexts/" in name for name in package.namelist())


@pytest.mark.parametrize("policy", [None, "OFF", "invalid"])
@pytest.mark.parametrize("stale_fixture", [False, True])
def test_qa_repack_allows_disabled_or_legacy_archives(tmp_path, policy, stale_fixture):
    binary = tmp_path / "build/Release"
    binary.mkdir(parents=True)
    for name in (
        "ep_weight_sharing_ctx_gen",
        "libonnxruntime.so",
        "libonnxruntime_providers_qnn.so",
        "libonnxruntime_providers_shared.so",
        "onnxruntime_perf_test",
        "onnxruntime_plugin_ep_onnx_test",
        "onnxruntime_provider_test",
    ):
        (binary / name).write_text(name)
    if policy is not None:
        (binary / "custom_op_policy.txt").write_text(policy + "\n")
    if stale_fixture:
        (binary / "custom_op").mkdir()
        (binary / "custom_op/stale.bin").write_text("previous fixture")
    archives = tmp_path / "archives"
    archives.mkdir()
    with tarfile.open(archives / "tests-linux-aarch64-manylinux.tar", "w") as archive:
        archive.add(binary, arcname="build/Release")
    result = subprocess.run(
        ["bash", str(SCRIPT), str(archives), str(tmp_path / "output"), "test"],
        capture_output=True,
        text=True,
        check=False,
    )
    passes = policy == "OFF" or (policy is None and not stale_fixture)
    assert (result.returncode == 0) == passes, result.stdout + result.stderr
    if passes:
        with zipfile.ZipFile(tmp_path / "output/test_package/onnxruntime-qnn-test-test_package.zip") as package:
            assert not any("/custom_op/" in name for name in package.namelist())


@pytest.mark.parametrize("arch", ["arm64", "arm64ec", "x86_64"])
@pytest.mark.parametrize("extra_crt", [False, True])
def test_windows_repack_uses_target_crt_requirements(tmp_path, arch, extra_crt):
    binary = tmp_path / "source/build/Release"
    binary.mkdir(parents=True)
    for name in (
        "ep_weight_sharing_ctx_gen.exe",
        "msvcp140.dll",
        "msvcp140_1.dll",
        "onnxruntime.dll",
        "onnxruntime_perf_test.exe",
        "onnxruntime_plugin_ep_onnx_test.exe",
        "onnxruntime_provider_test.exe",
        "onnxruntime_providers_qnn.dll",
        "onnxruntime_providers_shared.dll",
        "vcruntime140.dll",
    ):
        (binary / name).write_text(name)
    if extra_crt:
        (binary / "vcruntime140_1.dll").write_text("extra CRT")
    fixture = binary / "custom_op/contexts/73/myadd.bin"
    fixture.parent.mkdir(parents=True)
    fixture.write_text("context")
    archives = tmp_path / "archives"
    archives.mkdir()
    with zipfile.ZipFile(archives / f"tests-windows-{arch}.zip", "w") as archive:
        for path in binary.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(binary.parent))
    result = subprocess.run(
        ["bash", str(SCRIPT), str(archives), str(tmp_path / "output"), "test"],
        capture_output=True,
        text=True,
        check=False,
    )
    complete = arch != "x86_64" or extra_crt
    assert (result.returncode == 0) == complete, result.stdout + result.stderr
    if complete:
        with zipfile.ZipFile(tmp_path / "output/test_package/onnxruntime-qnn-test-test_package.zip") as package:
            assert package.read(f"windows-{arch}/custom_op/contexts/73/myadd.bin") == b"context"
            assert (f"windows-{arch}/vcruntime140_1.dll" in package.namelist()) == extra_crt
