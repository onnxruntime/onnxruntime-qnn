# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Exercise CustomOp target validation through the production CMake module."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[4] / "cmake/onnxruntime_unittests_udo.cmake"


@pytest.mark.parametrize("system,arch", [("Linux", "aarch64"), ("Windows", "arm64"), ("Android", "x86_64")])
@pytest.mark.parametrize("override", ["ON", "OFF", None])
def test_unsupported_custom_op_target(tmp_path: Path, system: str, arch: str, override: str | None) -> None:
    cmake = os.environ.get("CMAKE_EXECUTABLE") or shutil.which("cmake")
    assert cmake, "CMake is required; provision it and set CMAKE_EXECUTABLE"
    # No compiler or SDK is needed: unsupported ON must fail before tool discovery.
    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.20)\n"
        "project(CustomOpTargetCheck LANGUAGES NONE)\n"
        'set(CMAKE_HOST_SYSTEM_NAME "Linux")\n'
        'set(CMAKE_HOST_SYSTEM_PROCESSOR "x86_64")\n'
        f'set(CMAKE_SYSTEM_NAME "{system}")\n'
        f'set(onnxruntime_target_platform "{arch}")\n'
        f"set(ANDROID {'ON' if system == 'Android' else 'OFF'})\n"
        f'include("{MODULE.as_posix()}")\n'
        'file(WRITE "${CMAKE_BINARY_DIR}/option.txt" "${onnxruntime_QNN_BUILD_UDO_OP_PACKAGES}")\n'
    )
    build = tmp_path / "build"
    command = [cmake, "-S", str(tmp_path), "-B", str(build)]
    if override is not None:
        command.append(f"-Donnxruntime_QNN_BUILD_UDO_OP_PACKAGES={override}")
    result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=30)
    if override == "ON":
        assert result.returncode != 0
        assert "Linux x86_64 or Android aarch64 target" in " ".join((result.stdout + result.stderr).split())
    else:
        assert result.returncode == 0, result.stdout + result.stderr
        assert (build / "option.txt").read_text() == "OFF"
