#!/usr/bin/env python3
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import argparse
import logging
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import get_args

from ep_build import self_test
from ep_build.logging import initialize_logging
from ep_build.plan import (
    ALL_TASKS,
    HIDDEN_TASKS,
    PUBLIC_TASKS,
    SUMMARIZERS,
    TASK_DEPENDENCIES,
    Plan,
    depends,
    implementation_detail,
    public_task,
    task,
)
from ep_build.task import (
    CompositeTask,
    ConvertArchiveTask,
    ExtractArchiveTask,
    ListTasksTask,
    NoOpTask,
    RunExecutablesTask,
    Task,
)
from ep_build.tasks.build import (
    AdbTestsTask,
    BuildCustomOpPackagesTask,
    BuildEpDockerTask,
    BuildEpLinuxTask,
    BuildEpWindowsTask,
    GenerateCoverageTask,
    GenerateDiffCoverageTask,
    GenerateFileCoverageExcelTask,
    QdcTestsTask,
    RunAsanTask,
)
from ep_build.tasks.docker import (
    MANYLINUX_2_34_AARCH64_TAG,
    MANYLINUX_2_34_AARCH64_XCOMPILE_TAG,
    UBUNTU_22_04_X86_64_TAG,
    DockerBuildTask,
)
from ep_build.tasks.python import (
    CreateOrtVenvTask,
    CreateQdcVenvTask,
    OrtWheelGpuModelTestTask,
    OrtWheelSmokeTestTask,
    RunLinterTask,
)
from ep_build.tools import get_package_bin_dir, get_uv_cache_dir
from ep_build.typing import BuildConfigT, TargetPyVersionT
from ep_build.util import (
    DEFAULT_PYTHON,
    REPO_ROOT,
    git_head_sha,
    is_host_arm64,
    is_host_linux,
    is_host_mac,
    is_host_windows,
    is_host_x86_64,
    run_with_venv,
)
from scripts.all.ort_build_identity import validate_test_inputs

DOCKER_CCACHE_ROOT_ENV_VAR = "ORT_BUILD_DOCKER_CCACHE_ROOT"
ORT_PREBUILT_ROOT_ENV_VAR = "ORT_PREBUILT_ROOT"
ORT_TEST_ASSETS_ROOT_ENV_VAR = "ORT_TEST_ASSETS_ROOT"
QAIRT_SDK_ROOT_ENV_VAR = "QAIRT_SDK_ROOT"
QNN_SDK_ROOT_ENV_VAR = "QNN_SDK_ROOT"
SNPE_ROOT_ENV_VAR = "SNPE_ROOT"
DEFAULT_VENV_PATH = REPO_ROOT / "venv"


if __name__ == "__main__":
    initialize_logging()


def parse_arguments():
    help_description = """Build and test ONNX Runtime.

Environment variables
---------------------
  ANDROID_HOME/ANDROID_NDK_HOME
    If both are specified, they are used instead of installing known good
    versions into build/tools.

  JAVA_HOME
    If specified, it is used instead of installing a known good version into build/tools.

  ORT_BUILD_DOCKER_CCACHE_ROOT
    If specified, Docker builds will use this host path for storing ccache caches.

  ORT_TEST_CONFIG_PATH
    If specified, use this test configuration jsonc instead of the default when running
    "local" device tests, such as test_ort_local_android_aarch64.
    See qcom/scripts/linux/appium/configs for examples.

  ORT_BUILD_TOOLS_PATH
    If specified, use this directory for build-managed tools instead of build/tools.

  ORT_BUILD_UV_CACHE_PATH
    If specified, use this directory for the uv package cache instead of ~/.ort-uv-cache.
    UV_CACHE_DIR takes precedence over ORT_BUILD_UV_CACHE_PATH if both are set.

  ORT_NIGHTLY_BUILD
    If set to 1, instruct the ORT build to use a more verbose version string.

  ORT_PREBUILT_ROOT
    If specified, this will be used for the path of ORT prebuilt.

  ORT_TEST_ASSETS_ROOT
    Optional version-matched ORT source/test-assets root for prebuilt test tasks.

  QAIRT_SDK_ROOT
  QNN_SDK_ROOT
  SNPE_ROOT
    If specified, any of these will be used in place of the LKG QAIRT version.
    They are searched in the above order.

  QDC_API_TOKEN
    API token for use with testing in Qualcomm Device Cloud.
"""

    parser = argparse.ArgumentParser(
        description=help_description,
        formatter_class=argparse.RawTextHelpFormatter,
    )

    parser.add_argument(
        "task",
        type=str,
        nargs="*",
        help='Task(s) to run. Specify "list" to show all tasks.',
    )

    parser.add_argument(
        "--config", choices=get_args(BuildConfigT), default="Release", help="The configuration to build."
    )

    parser.add_argument("--dry-run", action="store_true", help="Print the plan, rather than running it.")
    parser.add_argument(
        "--only",
        action="store_true",
        help="Run only the listed task(s), skipping any dependencies.",
    )
    parser.add_argument(
        "--docker-ccache-root",
        type=Path,
        help=f"If specified, enable ccache for Docker builds and a subdirectory of this as the cache. Overrides {DOCKER_CCACHE_ROOT_ENV_VAR}.",
    )
    parser.add_argument(
        "--print-task-graph",
        action="store_true",
        help="Print the task library in DOT format and exit. Combine with --task to highlight what would run.",
    )
    parser.add_argument(
        "--ort-prebuilt",
        type=Path,
        help="Path to ORT Prebuilt.",
    )
    parser.add_argument(
        "--ort-test-assets",
        type=Path,
        help=(
            "Path to version-matched ORT test assets. The directory must contain "
            "VERSION_NUMBER and the upstream onnxruntime/test/testdata tree. "
            "Prebuilt tests also require the matching plugin model-test runner under the SDK's bin directory."
        ),
    )
    parser.add_argument(
        "--qairt-sdk",
        type=Path,
        help=f"Path to QAIRT SDK. Overrides default version and {QAIRT_SDK_ROOT_ENV_VAR}, {QNN_SDK_ROOT_ENV_VAR}, and {SNPE_ROOT_ENV_VAR} environment variables.",
    )
    parser.add_argument("--skip", metavar="TASK_RE", type=str, nargs="+", help="List of tasks to skip.")
    parser.add_argument(
        "--target-py-version",
        choices=["3.10", "3.11", "3.12", "3.13", "3.14", "None"],
        default="3.10" if is_host_linux() else "3.12",
        help="Build a wheel for this version of Python",
    )
    parser.add_argument(
        "--venv-path",
        default=DEFAULT_VENV_PATH,
        type=Path,
        help=f"Where to create a virtual environment for the build. Default: {DEFAULT_VENV_PATH}.",
    )
    parser.add_argument(
        "--build-nuget",
        action="store_true",
        help="Enable building NuGet packages for .NET bindings.",
    )
    parser.add_argument(
        "--build-archive",
        action="store_true",
        help="Enable building archive.",
    )
    parser.add_argument(
        "--build-aar",
        action="store_true",
        help="Enable building Android AAR package.",
    )
    parser.add_argument(
        "--use_qairt_api",
        action="store_true",
        help="Enable QAIRT C++ API path (experimental).",
    )

    args = parser.parse_args()
    if args.target_py_version.lower() == "none":
        args.target_py_version = None
    return args


class _SourcePytestsTask(Task):
    """Runs pytest on the repository source (not the wheel); provisions CMake for Linux-only tests."""

    def __init__(self, venv: Path, include_linux_tests: bool) -> None:
        super().__init__("Running source pytests")
        self._venv = venv
        self._include_linux_tests = include_linux_tests

    def does_work(self) -> bool:
        return True

    def run_task(self) -> None:
        env = os.environ.copy()
        if self._include_linux_tests:
            cmake_bin = get_package_bin_dir(self._venv, "cmake_linux_x86_64") / "cmake"
            env["CMAKE_EXECUTABLE"] = str(cmake_bin)
        run_with_venv(
            self._venv,
            ["python", "-m", "pytest", "-q"],
            env=env,
            cwd=REPO_ROOT,
        )


def _needs_custom_op_package_builder() -> bool:
    return (
        is_host_linux()
        and is_host_x86_64()
        and os.environ.get("ORT_QNN_BUILD_UDO_OP_PACKAGES") != "OFF"
        and not os.environ.get("ORT_QNN_UDO_HOST_BUILD")
    )


class TaskLibrary:
    """
    The collection of tasks the build is capable of running and the relationships between them.
    In other words, this is the dependency graph.
    """

    def __init__(
        self,
        python_executable: Path,
        venv_path: Path,
        config: BuildConfigT,
        target_py_version: TargetPyVersionT | None,
        ort_prebuilt_root: Path | None,
        qairt_sdk_root: Path | None,
        docker_ccache_root: Path | None,
        build_nuget: bool,
        build_archive: bool,
        build_aar: bool,
        use_qairt_api: bool = False,
    ) -> None:
        self.__python_executable = python_executable
        self.__venv_path = venv_path
        self.__config: BuildConfigT = config
        # pylance somehow cannot correctly deduce the type of self.__target_py_version
        self.__target_py_version: TargetPyVersionT | None = target_py_version
        self.__ort_prebuilt_root = ort_prebuilt_root
        self.__qairt_sdk_root = qairt_sdk_root
        self.__docker_ccache_root = docker_ccache_root
        self.__build_nuget = build_nuget
        self.__build_archive = build_archive
        self.__build_aar = build_aar
        self.__use_qairt_api = use_qairt_api

    @staticmethod
    def to_dot(highlight: list[str] | None = None) -> str:
        """
        Used by --print-task-graph to create a GraphViz representation of the build graph.
        """
        elements: list[str] = []
        for tsk in ALL_TASKS:
            task_attrs: list[str] = []
            if tsk in PUBLIC_TASKS:
                task_attrs.append("style=filled")
            if highlight and tsk in highlight:
                task_attrs.append("penwidth=4.0")
            if len(task_attrs) > 0:
                elements.append(f"{tsk} [{' '.join(task_attrs)}]")
            else:
                elements.append(tsk)
        for tsk in TASK_DEPENDENCIES:
            for dep in TASK_DEPENDENCIES[tsk]:
                elements.append(f"{tsk} -> {dep}")
        elements_str = "\n".join([f"  {element};" for element in elements])
        return f"digraph {{\n{elements_str}\n}}"

    @implementation_detail
    @depends(["create_venv"])
    def _build_ort_linux_aarch64_manylinux_2_34(self, plan: Plan) -> str:
        """In-container build steps for aarch64-manylinux_2_34. Not to be used outside of Docker."""
        extra_args = [
            "--qnn-arch-abi=aarch64-oe-linux-gcc11.2",
        ]

        env = os.environ.copy()
        if self.__docker_ccache_root is not None:
            ccache_dir = self.__docker_ccache_root / "linux-aarch64-manylinux_2_34"
            env["CCACHE_DIR"] = str(ccache_dir)
        else:
            extra_args.append("--no-use-cache")

        return plan.add_step(
            BuildEpLinuxTask(
                None,
                self.__venv_path,
                "linux",
                "aarch64_manylinux_2_34",
                self.__config,
                self.__target_py_version,
                self.__ort_prebuilt_root,
                self.__qairt_sdk_root,
                "build",
                extra_args=extra_args,
                env=env,
                build_archive=self.__build_archive,
            )
        )

    def __make_aarch64_manylinux_2_34_cross_task(
        self,
        plan: Plan,
        step_id: str,
        *,
        qnn_internal_test_symbols: bool = False,
        build_dir_suffix: str | None = None,
    ) -> str:
        """Shared body for the aarch64 manylinux cross-compile inner tasks."""
        extra_args = [
            "--qnn-arch-abi=aarch64-oe-linux-gcc11.2",
            "--cross-compile",
        ]

        env = os.environ.copy()
        if self.__docker_ccache_root is not None:
            ccache_dir = self.__docker_ccache_root / "linux-aarch64-manylinux_2_34-cross"
            env["CCACHE_DIR"] = str(ccache_dir)
        else:
            extra_args.append("--no-use-cache")

        return plan.add_step(
            BuildEpLinuxTask(
                None,
                self.__venv_path,
                "linux",
                "aarch64_manylinux_2_34",
                self.__config,
                self.__target_py_version,
                self.__ort_prebuilt_root,
                self.__qairt_sdk_root,
                "build",
                extra_args=extra_args,
                env=env,
                build_archive=self.__build_archive,
                qnn_internal_test_symbols=qnn_internal_test_symbols,
                build_dir_suffix=build_dir_suffix,
            ),
            step_id=step_id,
        )

    @implementation_detail
    @depends(["create_venv"])
    def _build_ort_linux_aarch64_manylinux_2_34_cross(self, plan: Plan) -> str:
        """Cross-compile aarch64 from x86_64 container using LLVM toolchain."""
        return self.__make_aarch64_manylinux_2_34_cross_task(plan, "_build_ort_linux_aarch64_manylinux_2_34_cross")

    @implementation_detail
    @depends(["create_venv"])
    def _build_ort_linux_aarch64_manylinux_2_34_internal_symbols(self, plan: Plan) -> str:
        """In-container internal-symbol build steps for aarch64-manylinux_2_34."""
        extra_args = [
            "--qnn-arch-abi=aarch64-oe-linux-gcc11.2",
        ]

        env = os.environ.copy()
        if self.__docker_ccache_root is not None:
            ccache_dir = self.__docker_ccache_root / "linux-aarch64-manylinux_2_34"
            env["CCACHE_DIR"] = str(ccache_dir)
        else:
            extra_args.append("--no-use-cache")

        return plan.add_step(
            BuildEpLinuxTask(
                None,
                self.__venv_path,
                "linux",
                "aarch64_manylinux_2_34",
                self.__config,
                self.__target_py_version,
                self.__ort_prebuilt_root,
                self.__qairt_sdk_root,
                "build",
                extra_args=extra_args,
                env=env,
                build_archive=self.__build_archive,
                qnn_internal_test_symbols=True,
                build_dir_suffix="internal-symbols",
            )
        )

    @implementation_detail
    @depends(["create_venv"])
    def _build_ort_linux_aarch64_manylinux_2_34_internal_symbols_cross(self, plan: Plan) -> str:
        """Cross-compile aarch64 internal-symbol build from x86_64 container using LLVM toolchain."""
        return self.__make_aarch64_manylinux_2_34_cross_task(
            plan,
            "_build_ort_linux_aarch64_manylinux_2_34_internal_symbols_cross",
            qnn_internal_test_symbols=True,
            build_dir_suffix="internal-symbols",
        )

    @implementation_detail
    @depends(["create_venv"])
    def _build_ort_linux_x86_64_ubuntu_22_04(self, plan: Plan) -> str:
        """In-container build steps for x86_64-ubuntu_22_04. Not to be used outside of Docker."""
        extra_args = []

        env = os.environ.copy()
        if self.__docker_ccache_root is not None:
            ccache_dir = self.__docker_ccache_root / "linux-x86_64-ubuntu_22_04"
            env["CCACHE_DIR"] = str(ccache_dir)
        else:
            extra_args.append("--no-use-cache")

        return plan.add_step(
            BuildEpLinuxTask(
                None,
                self.__venv_path,
                "linux",
                "x86_64_ubuntu_22_04",
                self.__config,
                self.__target_py_version,
                self.__ort_prebuilt_root,
                self.__qairt_sdk_root,
                "build",
                extra_args=extra_args if extra_args else None,
                env=env,
                build_archive=self.__build_archive,
            )
        )

    @implementation_detail
    @depends(["create_venv"])
    def _build_ort_linux_x86_64_ubuntu_22_04_internal_symbols(self, plan: Plan) -> str:
        """In-container internal-symbol build steps for x86_64-ubuntu_22_04."""
        extra_args = []

        env = os.environ.copy()
        if self.__docker_ccache_root is not None:
            ccache_dir = self.__docker_ccache_root / "linux-x86_64-ubuntu_22_04"
            env["CCACHE_DIR"] = str(ccache_dir)
        else:
            extra_args.append("--no-use-cache")

        return plan.add_step(
            BuildEpLinuxTask(
                None,
                self.__venv_path,
                "linux",
                "x86_64_ubuntu_22_04",
                self.__config,
                self.__target_py_version,
                self.__ort_prebuilt_root,
                self.__qairt_sdk_root,
                "build",
                extra_args=extra_args if extra_args else None,
                env=env,
                build_archive=self.__build_archive,
                qnn_internal_test_symbols=True,
                build_dir_suffix="internal-symbols",
            )
        )

    if is_host_linux() or is_host_mac():

        @task
        @depends(["build_ort_android_aarch64"])
        def archive_ort_android_aarch64(self, plan: Plan) -> str:
            if is_host_linux() or is_host_mac():
                return plan.add_step(
                    BuildEpLinuxTask(
                        "Archiving ONNX Runtime for Android",
                        self.__venv_path,
                        "android",
                        "aarch64",
                        self.__config,
                        None,  # target-py_version
                        self.__ort_prebuilt_root,
                        self.__qairt_sdk_root,
                        "archive",
                        extra_args=["--build-java"] if self.__build_aar else None,
                    )
                )
            else:
                raise NotImplementedError("Archiving for Android on this host is not supported.")

    if is_host_linux() or is_host_mac():

        @task
        @depends(
            [
                "build_ort_linux_aarch64_manylinux_2_34",
                "create_venv",
                (_needs_custom_op_package_builder(), "build_custom_op_packages"),
            ]
        )
        def archive_ort_linux_aarch64_manylinux_2_34(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpLinuxTask(
                    "Archiving ONNX Runtime for Linux",
                    self.__venv_path,
                    "linux",
                    "aarch64_manylinux_2_34",
                    self.__config,
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "archive",
                )
            )

        @task
        @depends(
            [
                "build_ort_linux_aarch64_manylinux_2_34_internal_symbols",
                "create_venv",
                (_needs_custom_op_package_builder(), "build_custom_op_packages"),
            ]
        )
        def archive_ort_linux_aarch64_manylinux_2_34_internal_symbols(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpLinuxTask(
                    "Archiving ONNX Runtime for Linux with QNN EP internal unit-test symbols",
                    self.__venv_path,
                    "linux",
                    "aarch64_manylinux_2_34",
                    self.__config,
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "archive",
                    qnn_internal_test_symbols=True,
                    build_dir_suffix="internal-symbols",
                )
            )

    if (is_host_linux() and is_host_x86_64()) or is_host_mac():

        @task
        @depends(
            ["build_ort_linux_aarch64_oe_gcc11_2", (_needs_custom_op_package_builder(), "build_custom_op_packages")]
        )
        def archive_ort_linux_aarch64_oe_gcc11_2(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpLinuxTask(
                    "Archiving ONNX Runtime for Linux",
                    self.__venv_path,
                    "linux",
                    "aarch64_oe_gcc11_2",
                    self.__config,
                    None,  # target-py_version
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "archive",
                )
            )

    if is_host_linux() and is_host_x86_64():

        @task
        @depends(["build_ort_linux_x86_64"])
        def archive_ort_linux_x86_64(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpLinuxTask(
                    "Archiving ONNX Runtime for Linux",
                    self.__venv_path,
                    "linux",
                    "x86_64",
                    self.__config,
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "archive",
                )
            )

        @task
        @depends(["build_ort_linux_x86_64_ubuntu_22_04", "create_venv"])
        def archive_ort_linux_x86_64_ubuntu_22_04(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpLinuxTask(
                    "Archiving ONNX Runtime for Linux x86_64 Ubuntu 22.04",
                    self.__venv_path,
                    "linux",
                    "x86_64_ubuntu_22_04",
                    self.__config,
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "archive",
                )
            )

        @task
        @depends(["build_ort_linux_x86_64_ubuntu_22_04_internal_symbols", "create_venv"])
        def archive_ort_linux_x86_64_ubuntu_22_04_internal_symbols(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpLinuxTask(
                    "Archiving ONNX Runtime for Linux x86_64 Ubuntu 22.04 with QNN EP internal unit-test symbols",
                    self.__venv_path,
                    "linux",
                    "x86_64_ubuntu_22_04",
                    self.__config,
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "archive",
                    qnn_internal_test_symbols=True,
                    build_dir_suffix="internal-symbols",
                )
            )

    if is_host_windows():

        @task
        @depends(["build_ort_windows_arm64"])
        def archive_ort_windows_arm64(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpWindowsTask(
                    "Archiving ONNX Runtime for Windows on ARM64",
                    self.__venv_path,
                    "arm64",
                    self.__config,
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "archive",
                )
            )

    if is_host_windows():

        @task
        @depends(["build_ort_windows_arm64_internal_symbols"])
        def archive_ort_windows_arm64_internal_symbols(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpWindowsTask(
                    "Archiving Windows ARM64 QNN internal-symbol tests for device validation",
                    self.__venv_path,
                    "arm64",
                    self.__config,
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "archive",
                    qnn_internal_test_symbols=True,
                )
            )

    if is_host_windows():

        @task
        @depends(["build_ort_windows_arm64ec"])
        def archive_ort_windows_arm64ec(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpWindowsTask(
                    "Archiving ONNX Runtime for Windows on ARM64ec",
                    self.__venv_path,
                    "arm64ec",
                    self.__config,
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "archive",
                )
            )

    if is_host_windows():

        @task
        @depends(["build_ort_windows_arm64x"])
        def archive_ort_windows_arm64x(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpWindowsTask(
                    "Archiving ONNX Runtime for Windows on ARM64x",
                    self.__venv_path,
                    "arm64ec",
                    self.__config,
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "archive",
                    build_as_x=True,
                )
            )

    if is_host_windows() and is_host_x86_64():

        @task
        @depends(["build_ort_windows_x86_64"])
        def archive_ort_windows_x86_64(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpWindowsTask(
                    "Archiving ONNX Runtime for Windows on x86_64",
                    self.__venv_path,
                    "x86_64",
                    self.__config,
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "archive",
                )
            )

    @public_task("Build the global testdata archive (zip + tar.bz2)")
    def archive_testdata(self, plan: Plan) -> str:
        return plan.add_step(
            RunExecutablesTask(
                "Building the testdata archive",
                [
                    [
                        str(self.__python_executable),
                        str(REPO_ROOT / "qcom" / "scripts" / "all" / "archive_testdata.py"),
                        *([f"--ort-prebuilt={self.__ort_prebuilt_root}"] if self.__ort_prebuilt_root else []),
                    ]
                ],
            )
        )

    if is_host_linux() and is_host_x86_64():

        @public_task("Build with AddressSanitizer and run unit tests under ASan (Linux x86_64, Debug)")
        @depends(["create_venv"])
        def asan_linux_x86_64(self, plan: Plan) -> str:
            build_dir = REPO_ROOT / "build" / "linux-x86_64"
            return plan.add_step(
                CompositeTask(
                    "ASan build and test",
                    [
                        BuildEpLinuxTask(
                            "Building ONNX Runtime for Linux (Debug + ASan)",
                            self.__venv_path,
                            "linux",
                            "x86_64",
                            "Debug",
                            None,  # target_py_version: ASan task does not exercise the Python wheel
                            self.__ort_prebuilt_root,
                            self.__qairt_sdk_root,
                            "build",
                            extra_args=["--enable-asan"],
                        ),
                        RunAsanTask(
                            "Running tests under ASan",
                            self.__venv_path,
                            build_dir,
                            config="Debug",
                            ort_prebuilt_root=self.__ort_prebuilt_root,
                        ),
                    ],
                )
            )

    @public_task("Build ONNX Runtime for this host's native architecture")
    @depends(
        [
            (is_host_linux(), "build_ort_linux_host"),
            (is_host_windows(), "build_ort_windows_host"),
        ]
    )
    def build(self, plan: Plan) -> str:
        return plan.add_step(NoOpTask())

    if is_host_linux() and is_host_x86_64():

        @public_task("Build HTP CustomOp packages without compiling ONNX Runtime")
        @depends(["create_venv"])
        def build_custom_op_packages(self, plan: Plan) -> str:
            return plan.add_step(BuildCustomOpPackagesTask(self.__venv_path, self.__config, self.__qairt_sdk_root))

    if is_host_linux() or is_host_mac():

        @task
        @depends(["create_venv"])
        def build_ort_android_aarch64(self, plan: Plan) -> str:
            if is_host_linux() or is_host_mac():
                extra_args = ["--no-warnings-as-errors"]
                if self.__build_aar:
                    extra_args.append("--build-java")
                return plan.add_step(
                    BuildEpLinuxTask(
                        "Building ONNX Runtime for Android",
                        self.__venv_path,
                        "android",
                        "aarch64",
                        self.__config,
                        None,  # target_py_version
                        self.__ort_prebuilt_root,
                        self.__qairt_sdk_root,
                        "build",
                        extra_args=extra_args,
                        build_archive=self.__build_archive,
                    )
                )
            else:
                raise NotImplementedError("Building for Android on this host is not supported.")

    @task
    @depends(
        [
            (is_host_x86_64(), "docker_build_manylinux_2_34_cross"),
            (not is_host_x86_64(), "docker_build_manylinux_2_34_aarch64"),
        ]
    )
    def build_ort_linux_aarch64_manylinux_2_34(self, plan: Plan) -> str:
        if is_host_x86_64():
            return plan.add_step(
                BuildEpDockerTask(
                    "Cross-compiling ONNX Runtime for Linux on AArch64 manylinux_2_34",
                    "aarch64_manylinux_2_34",
                    self.__config,
                    self.__target_py_version,
                    self.__qairt_sdk_root,
                    self.__docker_ccache_root,
                    self.__build_archive,
                    inner_task="_build_ort_linux_aarch64_manylinux_2_34_cross",
                    docker_tag=MANYLINUX_2_34_AARCH64_XCOMPILE_TAG,
                    platform="linux/amd64",
                    python="python3",
                    venv_name="venv.build.cross",
                    clean_build_dir=True,
                ),
            )
        return plan.add_step(
            BuildEpDockerTask(
                "Building ONNX Runtime for Linux on AArch64 manylinux_2_34",
                "aarch64_manylinux_2_34",
                self.__config,
                self.__target_py_version,
                self.__qairt_sdk_root,
                self.__docker_ccache_root,
                self.__build_archive,
            ),
        )

    @public_task("Build ONNX Runtime for Linux ARM64 with QNN EP internal unit-test symbols")
    @depends(
        [
            (is_host_x86_64(), "docker_build_manylinux_2_34_cross"),
            (not is_host_x86_64(), "docker_build_manylinux_2_34_aarch64"),
        ]
    )
    def build_ort_linux_aarch64_manylinux_2_34_internal_symbols(self, plan: Plan) -> str:
        if is_host_x86_64():
            return plan.add_step(
                BuildEpDockerTask(
                    "Cross-compiling ONNX Runtime for Linux on AArch64 manylinux_2_34 with QNN EP internal unit-test symbols",
                    "aarch64_manylinux_2_34",
                    self.__config,
                    self.__target_py_version,
                    self.__qairt_sdk_root,
                    self.__docker_ccache_root,
                    self.__build_archive,
                    inner_task="_build_ort_linux_aarch64_manylinux_2_34_internal_symbols_cross",
                    docker_tag=MANYLINUX_2_34_AARCH64_XCOMPILE_TAG,
                    platform="linux/amd64",
                    build_dir_suffix="internal-symbols",
                    python="python3",
                    venv_name="venv.build.cross",
                    clean_build_dir=True,
                ),
            )
        return plan.add_step(
            BuildEpDockerTask(
                "Building ONNX Runtime for Linux on AArch64 manylinux_2_34 with QNN EP internal unit-test symbols",
                "aarch64_manylinux_2_34",
                self.__config,
                self.__target_py_version,
                self.__qairt_sdk_root,
                self.__docker_ccache_root,
                self.__build_archive,
                inner_task="_build_ort_linux_aarch64_manylinux_2_34_internal_symbols",
                build_dir_suffix="internal-symbols",
            ),
        )

    if (is_host_linux() and is_host_x86_64()) or is_host_mac():

        @task
        @depends(["create_venv"])
        def build_ort_linux_aarch64_oe_gcc11_2(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpLinuxTask(
                    "Building ONNX Runtime for Linux on AArch64 OE GCC 11.2",
                    self.__venv_path,
                    "linux",
                    "aarch64_oe_gcc11_2",
                    self.__config,
                    None,  # target-py-version
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "build",
                    build_archive=self.__build_archive,
                )
            )

    if is_host_linux():

        @task
        @depends(
            [
                (is_host_arm64(), "_build_ort_linux_aarch64_manylinux_2_34"),
                (is_host_x86_64(), "build_ort_linux_x86_64"),
            ]
        )
        def build_ort_linux_host(self, plan: Plan) -> str:
            return plan.add_step(NoOpTask())

    if is_host_linux() and is_host_x86_64():

        @task
        @depends(["create_venv"])
        def build_ort_linux_x86_64(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpLinuxTask(
                    "Building ONNX Runtime for Linux on x86_64",
                    self.__venv_path,
                    "linux",
                    "x86_64",
                    self.__config,
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "build",
                    build_archive=self.__build_archive,
                )
            )

        @public_task("Build ONNX Runtime for x86_64 with QNN EP internal test symbols")
        @depends(["create_venv"])
        def build_ort_linux_x86_64_internal_symbols(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpLinuxTask(
                    "Building ONNX Runtime for Linux on x86_64 with QNN EP internal test symbols",
                    self.__venv_path,
                    "linux",
                    "x86_64",
                    self.__config,
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "build",
                    qnn_internal_test_symbols=True,
                    build_dir_suffix="internal-symbols",
                )
            )

    @task
    @depends(["docker_build_ubuntu_22_04_x86_64"])
    def build_ort_linux_x86_64_ubuntu_22_04(self, plan: Plan) -> str:
        return plan.add_step(
            BuildEpDockerTask(
                "Building ONNX Runtime for Linux x86_64 on Ubuntu 22.04",
                "x86_64_ubuntu_22_04",
                self.__config,
                self.__target_py_version,
                self.__qairt_sdk_root,
                self.__docker_ccache_root,
                self.__build_archive,
                inner_task="_build_ort_linux_x86_64_ubuntu_22_04",
                docker_tag=UBUNTU_22_04_X86_64_TAG,
                platform="linux/amd64",
            ),
        )

    @public_task("Build ONNX Runtime for Linux x86_64 on Ubuntu 22.04 with QNN EP internal unit-test symbols")
    @depends(["docker_build_ubuntu_22_04_x86_64"])
    def build_ort_linux_x86_64_ubuntu_22_04_internal_symbols(self, plan: Plan) -> str:
        return plan.add_step(
            BuildEpDockerTask(
                "Building ONNX Runtime for Linux x86_64 on Ubuntu 22.04 with QNN EP internal unit-test symbols",
                "x86_64_ubuntu_22_04",
                self.__config,
                self.__target_py_version,
                self.__qairt_sdk_root,
                self.__docker_ccache_root,
                self.__build_archive,
                inner_task="_build_ort_linux_x86_64_ubuntu_22_04_internal_symbols",
                docker_tag=UBUNTU_22_04_X86_64_TAG,
                platform="linux/amd64",
                build_dir_suffix="internal-symbols",
            ),
        )

    if is_host_linux() and is_host_x86_64():

        @public_task("Coverage-instrumented build only, no report (Linux x86_64, RelWithDebInfo)")
        @depends(["create_venv"])
        def coverage_build_linux_x86_64(self, plan: Plan) -> str:
            # Coverage reports require instrumentation and the internal-symbol test
            # tier. Golden producers use build_ort_linux_x86_64_internal_symbols
            # instead, avoiding instrumentation when no report is needed.
            return plan.add_step(
                BuildEpLinuxTask(
                    "Building ONNX Runtime for Linux (RelWithDebInfo + coverage)",
                    self.__venv_path,
                    "linux",
                    "x86_64",
                    "RelWithDebInfo",
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "build",
                    extra_args=["--enable-coverage"],
                    qnn_internal_test_symbols=True,
                )
            )

        @public_task("Build with code coverage and generate HTML report (Linux x86_64, RelWithDebInfo)")
        @depends(["create_venv"])
        def coverage_linux_x86_64(self, plan: Plan) -> str:
            build_dir = REPO_ROOT / "build" / "linux-x86_64"
            return plan.add_step(
                CompositeTask(
                    "Coverage build, test, and report",
                    [
                        BuildEpLinuxTask(
                            "Building ONNX Runtime for Linux (RelWithDebInfo + coverage)",
                            self.__venv_path,
                            "linux",
                            "x86_64",
                            "RelWithDebInfo",
                            self.__target_py_version,
                            self.__ort_prebuilt_root,
                            self.__qairt_sdk_root,
                            "build",
                            extra_args=["--enable-coverage"],
                            qnn_internal_test_symbols=True,
                        ),
                        GenerateCoverageTask(
                            "Generating HTML coverage report",
                            self.__venv_path,
                            build_dir,
                            ort_prebuilt_root=self.__ort_prebuilt_root,
                        ),
                    ],
                )
            )

        @public_task("Generate a full coverage report from an existing Linux x86_64 coverage build")
        @depends(["create_venv"])
        def coverage_report_linux_x86_64(self, plan: Plan) -> str:
            build_dir = REPO_ROOT / "build" / "linux-x86_64"
            return plan.add_step(
                GenerateCoverageTask(
                    "Generating HTML coverage report",
                    self.__venv_path,
                    build_dir,
                    ort_prebuilt_root=self.__ort_prebuilt_root,
                )
            )

    if is_host_windows():

        @public_task("Build ONNX Runtime for ARM64 Windows")
        @depends(["create_venv"])
        def build_ort_windows_arm64(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpWindowsTask(
                    "Building ONNX Runtime for Windows on ARM64",
                    self.__venv_path,
                    "arm64",
                    self.__config,
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "build",
                    False,
                    self.__build_nuget,
                    self.__build_archive,
                    use_qairt_api=self.__use_qairt_api,
                )
            )

        @public_task("Build ONNX Runtime for ARM64 Windows with QNN EP internal test symbols")
        @depends(["create_venv"])
        def build_ort_windows_arm64_internal_symbols(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpWindowsTask(
                    "Building ONNX Runtime for Windows on ARM64 with QNN EP internal test symbols",
                    self.__venv_path,
                    "arm64",
                    self.__config,
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "build",
                    build_nuget=False,
                    build_archive=False,
                    qnn_internal_test_symbols=True,
                )
            )

    if is_host_windows():

        @public_task("Build ONNX Runtime for ARM64ec Windows")
        @depends(["create_venv"])
        def build_ort_windows_arm64ec(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpWindowsTask(
                    "Building ONNX Runtime for Windows on ARM64EC",
                    self.__venv_path,
                    "arm64ec",
                    self.__config,
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "build",
                    build_nuget=self.__build_nuget,
                    build_archive=self.__build_archive,
                )
            )

    if is_host_windows():

        @public_task("Build ONNX Runtime for ARM64x Windows")
        @depends(["create_venv"])
        def build_ort_windows_arm64x(self, plan: Plan) -> str:
            return plan.add_step(
                CompositeTask(
                    "Building ONNX Runtime for Windows on ARM64x",
                    [
                        BuildEpWindowsTask(
                            "Building ARM64 slice of ONNX Runtime for Windows on ARM64x",
                            self.__venv_path,
                            "arm64",
                            self.__config,
                            None,  # Never build the arm64 slice against Python
                            self.__ort_prebuilt_root,
                            self.__qairt_sdk_root,
                            "build",
                            build_as_x=True,
                        ),
                        BuildEpWindowsTask(
                            "Building ARM64ec slice of ONNX Runtime for Windows on ARM64x",
                            self.__venv_path,
                            "arm64ec",
                            self.__config,
                            self.__target_py_version,
                            self.__ort_prebuilt_root,
                            self.__qairt_sdk_root,
                            "build",
                            build_as_x=True,
                            build_nuget=self.__build_nuget,
                            build_archive=self.__build_archive,
                        ),
                    ],
                )
            )

    if is_host_windows():

        @task
        @depends(
            [
                (is_host_arm64(), "build_ort_windows_arm64"),
                (not is_host_arm64(), "build_ort_windows_x86_64"),
            ]
        )
        def build_ort_windows_host(self, plan: Plan) -> str:
            return plan.add_step(NoOpTask())

    if is_host_windows() and is_host_x86_64():

        @public_task("Build ONNX Runtime for x86_64")
        @depends(["create_venv"])
        def build_ort_windows_x86_64(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpWindowsTask(
                    "Building ONNX Runtime for Windows on x86_64",
                    self.__venv_path,
                    "x86_64",
                    self.__config,
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "build",
                    build_nuget=self.__build_nuget,
                    build_archive=self.__build_archive,
                )
            )

        @public_task("Build ONNX Runtime for x86_64 with QNN EP internal test symbols")
        @depends(["create_venv"])
        def build_ort_windows_x86_64_internal_symbols(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpWindowsTask(
                    "Building ONNX Runtime for Windows on x86_64 with QNN EP internal test symbols",
                    self.__venv_path,
                    "x86_64",
                    self.__config,
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "build",
                    build_nuget=False,
                    build_archive=False,
                    qnn_internal_test_symbols=True,
                )
            )

    @task
    def create_qdc_venv(self, plan: Plan) -> str:
        return plan.add_step(CreateQdcVenvTask(self.__python_executable, self.__venv_path))

    @task
    def create_venv(self, plan: Plan) -> str:
        return plan.add_step(CreateOrtVenvTask(self.__python_executable, self.__venv_path))

    if is_host_linux() and is_host_x86_64():

        @public_task("Generate coverage and diff reports from an existing Linux x86_64 coverage build")
        @depends(["create_venv"])
        def diff_coverage_linux_x86_64(self, plan: Plan) -> str:
            build_dir = REPO_ROOT / "build" / "linux-x86_64"
            # This task deliberately owns test/report generation from an already-built
            # binary. In coverage CI, that lets the workflow run snapshot-golden preflight
            # between coverage_build_linux_x86_64 and GenerateCoverageTask, before snapshot
            # and accuracy tests consume QNN_UT_SNAPSHOT_GOLDEN_DIR.
            return plan.add_step(
                CompositeTask(
                    "Coverage report and diff from existing build",
                    [
                        GenerateCoverageTask(
                            "Generating HTML coverage report",
                            self.__venv_path,
                            build_dir,
                            ort_prebuilt_root=self.__ort_prebuilt_root,
                        ),
                        GenerateDiffCoverageTask(
                            "Generating diff coverage report (Linux x86_64)",
                            self.__venv_path,
                            build_dir,
                            base_commit=os.environ.get("ORT_DIFF_BASE_COMMIT"),
                        ),
                    ],
                )
            )

    @task
    def docker_build_manylinux_2_34_aarch64(self, plan: Plan) -> str:
        return plan.add_step(
            DockerBuildTask(
                "Building manylinux_2_34 Docker image",
                REPO_ROOT / "qcom" / "scripts" / "linux" / "manylinux_2_34" / "Dockerfile",
                MANYLINUX_2_34_AARCH64_TAG,
                build_args={
                    "BUILD_UID": str(os.getuid()),
                    "BUILD_GID": str(os.getgid()),
                    "ORT_NIGHTLY_BUILD": os.environ.get("ORT_NIGHTLY_BUILD", "0"),
                    "ORT_VERSION_SUFFIX": os.environ.get("ORT_VERSION_SUFFIX", ""),
                },
            )
        )

    @task
    def docker_build_manylinux_2_34_cross(self, plan: Plan) -> str:
        return plan.add_step(
            DockerBuildTask(
                "Building manylinux_2_34 cross-compile Docker image",
                REPO_ROOT / "qcom" / "scripts" / "linux" / "manylinux_2_34_cross" / "Dockerfile",
                MANYLINUX_2_34_AARCH64_XCOMPILE_TAG,
                build_args={
                    "BUILD_UID": str(os.getuid()),
                    "BUILD_GID": str(os.getgid()),
                    "ORT_NIGHTLY_BUILD": os.environ.get("ORT_NIGHTLY_BUILD", "0"),
                    "ORT_VERSION_SUFFIX": os.environ.get("ORT_VERSION_SUFFIX", ""),
                },
                platform="linux/amd64",
            )
        )

    @task
    def docker_build_ubuntu_22_04_x86_64(self, plan: Plan) -> str:
        return plan.add_step(
            DockerBuildTask(
                "Building Ubuntu 22.04 x86_64 Docker image",
                REPO_ROOT / "qcom" / "scripts" / "linux" / "ubuntu_22_04" / "Dockerfile",
                UBUNTU_22_04_X86_64_TAG,
                build_args={
                    "BUILD_UID": str(os.getuid()),
                    "BUILD_GID": str(os.getgid()),
                    "ORT_NIGHTLY_BUILD": os.environ.get("ORT_NIGHTLY_BUILD", "0"),
                    "ORT_VERSION_SUFFIX": os.environ.get("ORT_VERSION_SUFFIX", ""),
                },
                platform="linux/amd64",
            )
        )

    if is_host_linux() and is_host_arm64():

        def __extract_ort_linux_aarch64_manylinux_2_34(self, *, internal_symbols: bool = False) -> CompositeTask:
            target_platform = "linux-aarch64_manylinux_2_34"
            if internal_symbols:
                target_platform += "-internal-symbols"
            config_prefix = "" if self.__config == "Release" else f"{self.__config}-"
            return CompositeTask(
                None,
                [
                    ExtractArchiveTask(
                        "Extracting per-arch ONNX Runtime archive",
                        REPO_ROOT / "build" / f"onnxruntime-tests-{config_prefix}{target_platform}.tar.bz2",
                        REPO_ROOT,
                    ),
                    RunExecutablesTask(
                        "Extracting global testdata archive",
                        [
                            [
                                str(self.__python_executable),
                                str(REPO_ROOT / "qcom" / "scripts" / "all" / "extract_testdata.py"),
                                "--target-platform",
                                target_platform,
                                "--config",
                                self.__config,
                                "--archive",
                                str(REPO_ROOT / "build" / "onnxruntime-testdata.tar.bz2"),
                            ]
                        ],
                    ),
                ],
            )

        @task
        def extract_ort_linux_aarch64_manylinux_2_34(self, plan: Plan) -> str:
            return plan.add_step(self.__extract_ort_linux_aarch64_manylinux_2_34())

        @task
        def extract_ort_linux_aarch64_manylinux_2_34_internal_symbols(self, plan: Plan) -> str:
            return plan.add_step(self.__extract_ort_linux_aarch64_manylinux_2_34(internal_symbols=True))

    @task
    def extract_ort_linux_x86_64(self, plan: Plan) -> str:
        return plan.add_step(
            CompositeTask(
                None,
                [
                    ExtractArchiveTask(
                        "Extracting per-arch ONNX Runtime archive",
                        REPO_ROOT / "build" / "onnxruntime-tests-linux-x86_64.tar.bz2",
                        REPO_ROOT,
                    ),
                    RunExecutablesTask(
                        "Extracting global testdata archive",
                        [
                            [
                                str(self.__python_executable),
                                str(REPO_ROOT / "qcom" / "scripts" / "all" / "extract_testdata.py"),
                                "--target-platform",
                                "linux-x86_64",
                                "--archive",
                                str(REPO_ROOT / "build" / "onnxruntime-testdata.tar.bz2"),
                            ]
                        ],
                    ),
                ],
            )
        )

    @task
    def extract_ort_linux_x86_64_ubuntu_22_04(self, plan: Plan) -> str:
        return plan.add_step(
            CompositeTask(
                None,
                [
                    ExtractArchiveTask(
                        "Extracting per-arch ONNX Runtime archive",
                        REPO_ROOT / "build" / "onnxruntime-tests-linux-x86_64_ubuntu_22_04.tar.bz2",
                        REPO_ROOT,
                    ),
                    RunExecutablesTask(
                        "Extracting global testdata archive",
                        [
                            [
                                str(self.__python_executable),
                                str(REPO_ROOT / "qcom" / "scripts" / "all" / "extract_testdata.py"),
                                "--target-platform",
                                "linux-x86_64_ubuntu_22_04",
                                "--archive",
                                str(REPO_ROOT / "build" / "onnxruntime-testdata.tar.bz2"),
                            ]
                        ],
                    ),
                ],
            )
        )

    @task
    def extract_ort_linux_x86_64_ubuntu_22_04_internal_symbols(self, plan: Plan) -> str:
        target_platform = "linux-x86_64_ubuntu_22_04-internal-symbols"
        config_prefix = "" if self.__config == "Release" else f"{self.__config}-"
        return plan.add_step(
            CompositeTask(
                None,
                [
                    ExtractArchiveTask(
                        "Extracting Linux x86_64 internal-symbol test archive",
                        REPO_ROOT / "build" / f"onnxruntime-tests-{config_prefix}{target_platform}.tar.bz2",
                        REPO_ROOT,
                    ),
                    RunExecutablesTask(
                        "Extracting global testdata archive",
                        [
                            [
                                str(self.__python_executable),
                                str(REPO_ROOT / "qcom" / "scripts" / "all" / "extract_testdata.py"),
                                "--target-platform",
                                target_platform,
                                "--config",
                                self.__config,
                                "--archive",
                                str(REPO_ROOT / "build" / "onnxruntime-testdata.tar.bz2"),
                            ]
                        ],
                    ),
                ],
            )
        )

    @task
    def extract_ort_windows_arm64(self, plan: Plan) -> str:
        return self._extract_windows_arm64_tests(plan)

    @task
    def extract_ort_windows_arm64_internal_symbols(self, plan: Plan) -> str:
        return self._extract_windows_arm64_tests(plan, internal_symbols=True)

    def _extract_windows_arm64_tests(self, plan: Plan, *, internal_symbols: bool = False) -> str:
        platform = "windows-arm64-internal-symbols" if internal_symbols else "windows-arm64"
        config_prefix = "" if self.__config == "Release" else f"{self.__config}-"
        return plan.add_step(
            CompositeTask(
                None,
                [
                    ExtractArchiveTask(
                        "Extracting per-arch ONNX Runtime archive",
                        REPO_ROOT / "build" / f"onnxruntime-tests-{config_prefix}{platform}.zip",
                        REPO_ROOT,
                    ),
                    RunExecutablesTask(
                        "Extracting global testdata archive",
                        [
                            [
                                str(self.__python_executable),
                                str(REPO_ROOT / "qcom" / "scripts" / "all" / "extract_testdata.py"),
                                "--target-platform",
                                platform,
                                "--build-config",
                                self.__config,
                                "--archive",
                                str(REPO_ROOT / "build" / "onnxruntime-testdata.zip"),
                            ]
                        ],
                    ),
                ],
            ),
            step_id=f"extract_ort_{platform.replace('-', '_')}",
        )

    @task
    def extract_ort_windows_x86_64(self, plan: Plan) -> str:
        return plan.add_step(
            CompositeTask(
                None,
                [
                    ExtractArchiveTask(
                        "Extracting per-arch ONNX Runtime archive",
                        REPO_ROOT / "build" / "onnxruntime-tests-windows-x86_64.zip",
                        REPO_ROOT,
                    ),
                    RunExecutablesTask(
                        "Extracting global testdata archive",
                        [
                            [
                                str(self.__python_executable),
                                str(REPO_ROOT / "qcom" / "scripts" / "all" / "extract_testdata.py"),
                                "--target-platform",
                                "windows-x86_64",
                                "--archive",
                                str(REPO_ROOT / "build" / "onnxruntime-testdata.zip"),
                            ]
                        ],
                    ),
                ],
            )
        )

    if is_host_linux() and is_host_x86_64():

        @public_task("Generate per-file coverage Excel from coverage.xml (Linux x86_64)")
        @depends(["coverage_linux_x86_64"])
        def file_coverage_excel_linux_x86_64(self, plan: Plan) -> str:
            build_dir = REPO_ROOT / "build" / "linux-x86_64"
            excel_file = build_dir / "RelWithDebInfo" / "coverage" / "per_file_coverage.xlsx"
            return plan.add_step(
                GenerateFileCoverageExcelTask(
                    "Generating per-file coverage Excel",
                    self.__venv_path,
                    build_dir,
                    excel_file,
                    git_head_sha(),
                )
            )

    if is_host_windows():

        @public_task("Generate build\\vs\\Debug\\onnxruntime.sln")
        @depends(["create_venv"])
        def generate_sln(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpWindowsTask(
                    "Generating Visual Studio .sln",
                    self.__venv_path,
                    "x86_64",
                    "Debug",
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "generate_sln",
                )
            )

    @public_task("Run the source linter")
    @depends(["create_venv"])
    def lint(self, plan: Plan) -> str:
        return plan.add_step(RunLinterTask(self.__venv_path))

    @public_task("Run the source linter and fix any issues automatically")
    @depends(["create_venv"])
    def lint_and_fix(self, plan: Plan) -> str:
        return plan.add_step(RunLinterTask(self.__venv_path, auto_fix=True))

    @public_task("Print a list of commonly used tasks; see also --task=list_all.")
    @depends(["list_public"])
    def list(self, plan: Plan) -> str:
        return plan.add_step(NoOpTask())

    @task
    def list_all(self, plan: Plan) -> str:
        return plan.add_step(ListTasksTask(ALL_TASKS, HIDDEN_TASKS))

    @task
    def list_public(self, plan: Plan) -> str:
        return plan.add_step(ListTasksTask(PUBLIC_TASKS, HIDDEN_TASKS))

    if is_host_linux() or is_host_windows():

        @public_task("Test ONNX Runtime")
        @depends(
            [
                (is_host_linux(), "test_ort_linux"),
                (is_host_windows(), "test_ort_windows"),
            ]
        )
        def test(self, plan: Plan) -> str:
            return plan.add_step(NoOpTask())

    if is_host_linux():

        @task
        @depends([(is_host_x86_64(), "test_ort_linux_x86_64")])
        def test_ort_linux(self, plan: Plan) -> str:
            return plan.add_step(NoOpTask())

    if is_host_linux() and is_host_arm64():

        @task
        @depends(["build_ort_linux_aarch64_manylinux_2_34"])
        def test_ort_linux_aarch64_manylinux_2_34(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpLinuxTask(
                    "Testing ONNX Runtime for ARM64 Linux",
                    self.__venv_path,
                    "linux",
                    "aarch64_manylinux_2_34",
                    self.__config,
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "test",
                )
            )

        @task
        @depends(["build_ort_linux_aarch64_manylinux_2_34_internal_symbols"])
        def test_ort_linux_aarch64_manylinux_2_34_internal_symbols(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpLinuxTask(
                    "Testing ONNX Runtime for ARM64 Linux with QNN EP internal unit-test symbols",
                    self.__venv_path,
                    "linux",
                    "aarch64_manylinux_2_34",
                    self.__config,
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "test",
                    qnn_internal_test_symbols=True,
                    build_dir_suffix="internal-symbols",
                )
            )

    if is_host_linux() and is_host_x86_64():

        @task
        @depends(["build_ort_linux_x86_64"])
        def test_ort_linux_x86_64(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpLinuxTask(
                    "Testing ONNX Runtime for Linux",
                    self.__venv_path,
                    "linux",
                    "x86_64",
                    self.__config,
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "test",
                )
            )

        @task
        @depends(["build_ort_linux_x86_64_internal_symbols"])
        def test_ort_linux_x86_64_internal_symbols(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpLinuxTask(
                    "Testing ONNX Runtime for Linux on x86_64 with QNN EP internal unit-test symbols",
                    self.__venv_path,
                    "linux",
                    "x86_64",
                    self.__config,
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "test",
                    qnn_internal_test_symbols=True,
                    build_dir_suffix="internal-symbols",
                )
            )

    if is_host_linux() and is_host_x86_64():

        @task
        @depends(["build_ort_linux_x86_64_ubuntu_22_04"])
        def test_ort_linux_x86_64_ubuntu_22_04(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpLinuxTask(
                    "Testing ONNX Runtime for Linux x86_64 Ubuntu 22.04",
                    self.__venv_path,
                    "linux",
                    "x86_64_ubuntu_22_04",
                    self.__config,
                    None,  # Tests run against the activated host venv; no per-version wheel venv needed.
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "test",
                )
            )

        @task
        @depends(["build_ort_linux_x86_64_ubuntu_22_04_internal_symbols"])
        def test_ort_linux_x86_64_ubuntu_22_04_internal_symbols(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpLinuxTask(
                    "Testing ONNX Runtime for Linux x86_64 Ubuntu 22.04 with QNN EP internal unit-test symbols",
                    self.__venv_path,
                    "linux",
                    "x86_64_ubuntu_22_04",
                    self.__config,
                    None,  # Tests run against the activated host venv; no per-version wheel venv needed.
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "test",
                    qnn_internal_test_symbols=True,
                    build_dir_suffix="internal-symbols",
                )
            )

    if is_host_linux() and is_host_arm64():

        @task
        @depends(["build_ort_linux_aarch64_manylinux_2_34"])
        def test_ort_linux_aarch64_manylinux_2_34_pygpu(self, plan: Plan) -> str:
            assert self.__target_py_version is not None
            return plan.add_step(
                OrtWheelGpuModelTestTask(
                    "Running GPU model tests on aarch64",
                    self.__venv_path,
                    "aarch64_manylinux_2_34",
                    self.__config,
                    self.__target_py_version,
                )
            )

    if is_host_linux() and is_host_arm64():

        @task
        @depends(["build_ort_linux_aarch64_manylinux_2_34"])
        def test_ort_linux_aarch64_manylinux_2_34_pysmoke(self, plan: Plan) -> str:
            assert self.__target_py_version is not None
            return plan.add_step(
                OrtWheelSmokeTestTask(
                    "Smoke testing aarch64 wheel",
                    self.__venv_path,
                    "aarch64_manylinux_2_34",
                    self.__config,
                    self.__target_py_version,
                )
            )

    if is_host_linux() or is_host_mac():

        @task
        @depends(["archive_ort_android_aarch64", "archive_testdata"])
        def test_ort_local_android_aarch64(self, plan: Plan) -> str:
            return plan.add_step(
                AdbTestsTask(
                    "Testing ONNX Runtime on directly connected Android device", self.__venv_path, "android", "aarch64"
                )
            )

    if is_host_linux() or is_host_mac():

        @task
        @depends(["archive_ort_linux_aarch64_manylinux_2_34", "archive_testdata"])
        def test_ort_local_linux_aarch64_manylinux_2_34(self, plan: Plan) -> str:
            return plan.add_step(
                AdbTestsTask(
                    "Testing ONNX Runtime for Ubuntu on directly connected device",
                    self.__venv_path,
                    "linux",
                    "aarch64_manylinux_2_34",
                )
            )

    if (is_host_linux() and is_host_x86_64()) or is_host_mac():

        @task
        @depends(["archive_ort_linux_aarch64_oe_gcc11_2", "archive_testdata"])
        def test_ort_local_linux_aarch64_oe_gcc11_2(self, plan: Plan) -> str:
            return plan.add_step(
                AdbTestsTask(
                    "Testing ONNX Runtime on directly connected Qualcomm Linux device",
                    self.__venv_path,
                    "linux",
                    "aarch64_oe_gcc11_2",
                )
            )

    if is_host_linux() or is_host_mac():

        @task
        @depends(["create_qdc_venv", "archive_ort_android_aarch64"])
        def test_ort_qdc_android_aarch64(self, plan: Plan) -> str:
            return plan.add_step(
                QdcTestsTask(
                    "Testing ONNX Runtime for Android in QDC",
                    self.__venv_path,
                    ["android"],
                    extra_args=[
                        "--append-android-package=onnx_models:model_tests/onnx_models",
                    ],
                )
            )

    if is_host_linux() or is_host_mac():

        @task
        @depends(
            [
                "create_qdc_venv",
                ((is_host_linux() and is_host_x86_64()) or is_host_mac(), "archive_ort_linux_aarch64_oe_gcc11_2"),
            ]
        )
        def test_ort_qdc_linux_aarch64_oe_gcc11_2(self, plan: Plan) -> str:
            return plan.add_step(
                CompositeTask(
                    None,
                    [
                        ConvertArchiveTask(
                            "Converting test archive to .zip",
                            REPO_ROOT / "build" / "onnxruntime-tests-linux-aarch64_oe_gcc11_2.tar.bz2",
                            REPO_ROOT / "build" / "onnxruntime-tests-linux-aarch64_oe_gcc11_2.zip",
                        ),
                        QdcTestsTask(
                            "Testing ONNX Runtime for Qualcomm Linux in QDC",
                            self.__venv_path,
                            ["qualcomm_linux"],
                            extra_args=[
                                "--append-qli-package=onnx_models:model_tests/onnx_models",
                            ],
                        ),
                    ],
                )
            )

    if is_host_windows() or is_host_linux():

        @task
        @depends(
            [
                "create_qdc_venv",
                (is_host_windows(), "archive_ort_windows_arm64"),
                (is_host_windows(), "archive_testdata"),
            ]
        )
        def test_ort_qdc_windows_arm64(self, plan: Plan) -> str:
            return self._add_windows_qdc_test(plan)

        @task
        @depends(
            [
                "create_qdc_venv",
                (is_host_windows(), "archive_ort_windows_arm64_internal_symbols"),
                (is_host_windows(), "archive_testdata"),
            ]
        )
        def test_ort_qdc_windows_arm64_internal_symbols(self, plan: Plan) -> str:
            return self._add_windows_qdc_test(plan, internal_symbols=True)

        def _add_windows_qdc_test(self, plan: Plan, internal_symbols: bool = False) -> str:
            extra_args = [
                f"--config={self.__config}",
                f"--windows-test-mode={os.environ.get('QDC_WINDOWS_TEST_MODE', 'full')}",
                # Preserve the existing full-suite allowance and queue admission timeout.
                "--job-timeout-minutes=180",
                "--queue-timeout-minutes=150",
            ]
            if internal_symbols:
                extra_args.append("--windows-internal-symbols")
            return plan.add_step(
                QdcTestsTask(
                    "Testing ONNX Runtime for Windows on ARM64 in QDC",
                    self.__venv_path,
                    ["windows"],
                    extra_args=extra_args,
                ),
                step_id=f"test_ort_qdc_windows_arm64{'_internal_symbols' if internal_symbols else ''}",
            )

    if is_host_windows():

        @task
        @depends(
            [
                (is_host_arm64(), "test_ort_windows_arm64"),
                (not is_host_arm64(), "test_ort_windows_x86_64"),
            ]
        )
        def test_ort_windows(self, plan: Plan) -> str:
            return plan.add_step(NoOpTask())

    if is_host_windows():

        @task
        @depends(["build_ort_windows_arm64"])
        def test_ort_windows_arm64(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpWindowsTask(
                    "Testing ONNX Runtime for Windows on ARM64",
                    self.__venv_path,
                    "arm64",
                    self.__config,
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "test",
                )
            )

    if is_host_windows():

        @task
        @depends(["build_ort_windows_arm64_internal_symbols"])
        def test_ort_windows_arm64_internal_symbols(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpWindowsTask(
                    "Testing ONNX Runtime for Windows on ARM64 with QNN EP internal test symbols",
                    self.__venv_path,
                    "arm64",
                    self.__config,
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "test",
                    qnn_internal_test_symbols=True,
                )
            )

    if is_host_windows():

        @task
        @depends(["build_ort_windows_arm64"])
        def test_ort_windows_arm64_pygpu(self, plan: Plan) -> str:
            assert self.__target_py_version is not None
            return plan.add_step(
                OrtWheelGpuModelTestTask(
                    "Running GPU model tests on ARM64",
                    self.__venv_path,
                    "arm64",
                    self.__config,
                    self.__target_py_version,
                )
            )

    if is_host_windows():

        @task
        @depends(["build_ort_windows_arm64"])
        def test_ort_windows_arm64_pysmoke(self, plan: Plan) -> str:
            assert self.__target_py_version is not None
            return plan.add_step(
                OrtWheelSmokeTestTask(
                    "Smoke testing ARM64 wheel",
                    self.__venv_path,
                    "arm64",
                    self.__config,
                    self.__target_py_version,
                )
            )

    if is_host_windows():

        @task
        @depends(["build_ort_windows_arm64ec"])
        def test_ort_windows_arm64ec(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpWindowsTask(
                    "Testing ONNX Runtime for Windows on ARM64EC",
                    self.__venv_path,
                    "arm64ec",
                    self.__config,
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "test",
                )
            )

    if is_host_windows():

        @task
        @depends(["build_ort_windows_arm64ec"])
        def test_ort_windows_arm64ec_pygpu(self, plan: Plan) -> str:
            assert self.__target_py_version is not None
            return plan.add_step(
                OrtWheelGpuModelTestTask(
                    "Running GPU model tests on ARM64ec",
                    self.__venv_path,
                    "arm64ec",
                    self.__config,
                    self.__target_py_version,
                )
            )

    if is_host_windows():

        @task
        @depends(["build_ort_windows_arm64ec"])
        def test_ort_windows_arm64ec_pysmoke(self, plan: Plan) -> str:
            assert self.__target_py_version is not None
            return plan.add_step(
                OrtWheelSmokeTestTask(
                    "Smoke testing ARM64ec wheel",
                    self.__venv_path,
                    "arm64ec",
                    self.__config,
                    self.__target_py_version,
                )
            )

    if is_host_windows():

        @task
        @depends(["build_ort_windows_arm64x"])
        def test_ort_windows_arm64x_pygpu(self, plan: Plan) -> str:
            assert self.__target_py_version is not None
            return plan.add_step(
                OrtWheelGpuModelTestTask(
                    "Running GPU model tests on ARM64x",
                    self.__venv_path,
                    "arm64x",
                    self.__config,
                    self.__target_py_version,
                )
            )

    if is_host_windows():

        @task
        @depends(["build_ort_windows_arm64x"])
        def test_ort_windows_arm64x_pysmoke(self, plan: Plan) -> str:
            assert self.__target_py_version is not None
            return plan.add_step(
                OrtWheelSmokeTestTask(
                    "Smoke testing ARM64x wheel",
                    self.__venv_path,
                    "arm64x",
                    self.__config,
                    self.__target_py_version,
                )
            )

    if is_host_windows() and is_host_x86_64():

        @task
        @depends(["build_ort_windows_x86_64"])
        def test_ort_windows_x86_64(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpWindowsTask(
                    "Testing ONNX Runtime for Windows on x86_64",
                    self.__venv_path,
                    "x86_64",
                    self.__config,
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "test",
                )
            )

        @task
        @depends(["build_ort_windows_x86_64_internal_symbols"])
        def test_ort_windows_x86_64_internal_symbols(self, plan: Plan) -> str:
            return plan.add_step(
                BuildEpWindowsTask(
                    "Testing ONNX Runtime for Windows on x86_64 with QNN EP internal test symbols",
                    self.__venv_path,
                    "x86_64",
                    self.__config,
                    self.__target_py_version,
                    self.__ort_prebuilt_root,
                    self.__qairt_sdk_root,
                    "test",
                    qnn_internal_test_symbols=True,
                )
            )

    @public_task("Run Python unit tests against the repository source (no wheel required)")
    @depends(["create_venv"])
    def test_source_pytests(self, plan: Plan) -> str:
        include_linux_tests = is_host_linux() and is_host_x86_64()
        return plan.add_step(_SourcePytestsTask(self.__venv_path, include_linux_tests))


def get_docker_ccache_root(root_from_args: Path | None) -> Path | None:
    ccache_root: Path | None = None
    if root_from_args is not None:
        ccache_root = root_from_args
    elif DOCKER_CCACHE_ROOT_ENV_VAR in os.environ:
        ccache_root = Path(os.environ[DOCKER_CCACHE_ROOT_ENV_VAR])
    else:
        # No ccache
        return None

    # Proactively create this so docker doesn't do it for us with an incorrect owner.
    ccache_root.mkdir(parents=True, exist_ok=True)

    return ccache_root


def get_ort_prebuilt_root(root_from_args: Path | None) -> Path | None:
    ort_prebuilt: Path | None = None
    if root_from_args is not None:
        ort_prebuilt = root_from_args
    elif ORT_PREBUILT_ROOT_ENV_VAR in os.environ:
        ort_prebuilt = Path(os.environ[ORT_PREBUILT_ROOT_ENV_VAR])
    else:
        # Let the build fetch ORT
        return None

    if not ort_prebuilt.exists():
        raise FileNotFoundError(f"ORT Prebuilt root {ort_prebuilt} does not exist.")

    return ort_prebuilt


def _tasks_require_ort_test_assets(tasks: list[str], build_aar: bool) -> bool:
    test_execution_tasks = {
        "asan_linux_x86_64",
        "coverage_linux_x86_64",
        "coverage_report_linux_x86_64",
        "diff_coverage_linux_x86_64",
    }

    def task_requires_assets(task: str, visited: set[str]) -> bool:
        if task == "test" or task.startswith("test_ort_") or task in test_execution_tasks:
            return True
        if task in visited:
            return False
        visited.add(task)
        return any(task_requires_assets(dependency, visited) for dependency in TASK_DEPENDENCIES.get(task, []))

    return build_aar or any(task_requires_assets(task, set()) for task in tasks)


def get_ort_test_assets_root(
    root_from_args: Path | None,
    ort_prebuilt_root: Path | None,
    tasks: list[str],
    build_aar: bool,
) -> Path | None:
    root = root_from_args
    if root is None and ORT_TEST_ASSETS_ROOT_ENV_VAR in os.environ:
        root = Path(os.environ[ORT_TEST_ASSETS_ROOT_ENV_VAR])

    assets_required = ort_prebuilt_root is not None and _tasks_require_ort_test_assets(tasks, build_aar)
    if root is None:
        if assets_required:
            raise ValueError(f"Prebuilt ORT test tasks require --ort-test-assets or {ORT_TEST_ASSETS_ROOT_ENV_VAR}.")
        return None

    if not root.is_dir():
        raise FileNotFoundError(f"ORT test-assets root does not exist: {root}")

    validate_test_inputs(str(ort_prebuilt_root) if ort_prebuilt_root is not None else "", str(root))

    if build_aar:
        sigmoid = root / "java" / "src" / "test" / "android" / "app" / "src" / "androidTest" / "assets" / "sigmoid.ort"
        if not sigmoid.is_file():
            raise FileNotFoundError(f"ORT Android test asset does not exist: {sigmoid}")

    if ort_prebuilt_root is not None:
        if assets_required:
            windows_target = any("windows" in task for task in tasks) or (
                is_host_windows() and not any("linux" in task or "android" in task for task in tasks)
            )
            runner_name = "onnxruntime_plugin_ep_onnx_test" + (".exe" if windows_target else "")
            runner = ort_prebuilt_root / "bin" / runner_name
            if not runner.is_file():
                raise FileNotFoundError(f"Prebuilt ORT tests require the matching plugin model-test runner: {runner}")
            if not windows_target and is_host_linux() and not os.access(runner, os.X_OK):
                raise ValueError(f"Prebuilt ORT plugin model-test runner is not executable: {runner}")

    return root.resolve()


def get_qairt_sdk_root(root_from_args: Path | None) -> Path | None:
    qairt_sdk: Path | None = None
    if root_from_args is not None:
        qairt_sdk = root_from_args
    elif QAIRT_SDK_ROOT_ENV_VAR in os.environ:
        qairt_sdk = Path(os.environ[QAIRT_SDK_ROOT_ENV_VAR])
    elif QNN_SDK_ROOT_ENV_VAR in os.environ:
        qairt_sdk = Path(os.environ[QNN_SDK_ROOT_ENV_VAR])
    elif SNPE_ROOT_ENV_VAR in os.environ:
        qairt_sdk = Path(os.environ[SNPE_ROOT_ENV_VAR])
    else:
        # Let the build fetch QAIRT
        return None

    if not qairt_sdk.exists():
        raise FileNotFoundError(f"QAIRT SDK root {qairt_sdk} does not exist.")

    return qairt_sdk


def plan_from_dependencies(
    main_tasks: list[str],
    python_executable: Path,
    venv_path: Path,
    config: BuildConfigT,
    target_py_version: TargetPyVersionT | None,
    ort_prebuilt_root: Path | None,
    qairt_sdk_root: Path | None,
    docker_ccache_root: Path | None,
    build_nuget: bool,
    build_archive: bool,
    build_aar: bool,
    use_qairt_api: bool = False,
) -> Plan:
    """
    Uses a work list algorithm to create a Plan to build the given tasks and their
    dependencies in a valid order. This is the default planner.
    """
    task_library = TaskLibrary(
        python_executable,
        venv_path,
        config,
        target_py_version,
        ort_prebuilt_root,
        qairt_sdk_root,
        docker_ccache_root,
        build_nuget,
        build_archive,
        build_aar,
        use_qairt_api,
    )
    plan = Plan()

    # We always run summarizers, which perform conditional work on the output
    # of other steps.
    work_list = SUMMARIZERS

    # The work list is processed as a stack, so LIFO. We reverse the user-specified
    # tasks so that they (and their dependencies) can be expressed in a natural order.
    work_list.extend(reversed(main_tasks))

    for task_name in work_list:
        if not hasattr(task_library, task_name):
            logging.fatal(f"Task '{task_name}' does not exist.")
            sys.exit(1)

    while len(work_list) > 0:
        task_name = work_list.pop()
        if plan.has_step(task_name):
            continue
        unfulfilled_deps: list[str] = []
        for dep in TASK_DEPENDENCIES.get(task_name, []):
            if not plan.has_step(dep):
                unfulfilled_deps.append(dep)
                assert hasattr(task_library, dep), (
                    f"Non-existent task '{dep}' was declared as a dependency for '{task_name}'."
                )
        if len(unfulfilled_deps) == 0:
            # add task_name to plan
            task_adder: Callable[[Plan], str] = getattr(task_library, task_name)
            added_step = task_adder(plan)
            assert added_step == task_name, (
                f"Task function '{task_name}' added a task with incorrect id '{added_step}'."
            )
        else:
            # Look at task_name again later when its deps are satisfied
            work_list.append(task_name)
            work_list.extend(reversed(unfulfilled_deps))

    return plan


def plan_from_task_list(
    tasks: list[str],
    python_executable: Path,
    venv_path: Path,
    config: BuildConfigT,
    target_py_version: TargetPyVersionT | None,
    ort_prebuilt_root: Path | None,
    qairt_sdk_root: Path | None,
    docker_ccache_root: Path | None,
    build_nuget: bool,
    build_archive: bool,
    build_aar: bool,
    use_qairt_api: bool = False,
) -> Plan:
    """
    Planner that just instantiates the given tasks with no attempt made to satisfy dependencies.
    Used by --only.
    """
    task_library = TaskLibrary(
        python_executable,
        venv_path,
        config,
        target_py_version,
        ort_prebuilt_root,
        qairt_sdk_root,
        docker_ccache_root,
        build_nuget,
        build_archive,
        build_aar,
        use_qairt_api,
    )
    plan = Plan()
    for task_name in tasks:
        # add task_name to plan
        task_adder: Callable[[Plan], str] = getattr(task_library, task_name)
        task_adder(plan)
    return plan


def run_self_test():
    self_test.assert_task_dependencies_exist(TaskLibrary)
    self_test.assert_tasks_sorted()


def build_and_test():
    initialize_logging()

    args = parse_arguments()
    if args.use_qairt_api:
        if any(name != "build_ort_windows_arm64" for name in args.task):
            raise ValueError("--use_qairt_api is currently supported only by build_ort_windows_arm64")
        if args.build_nuget or args.build_archive or args.build_aar:
            raise ValueError("QAIRT API builds are experimental; release packaging is not supported yet")
    ort_prebuilt_root = get_ort_prebuilt_root(args.ort_prebuilt)
    if ort_prebuilt_root is not None:
        os.environ[ORT_PREBUILT_ROOT_ENV_VAR] = str(ort_prebuilt_root.resolve())
    ort_test_assets_root = get_ort_test_assets_root(
        args.ort_test_assets,
        ort_prebuilt_root,
        args.task,
        args.build_aar,
    )
    if ort_test_assets_root is not None:
        os.environ[ORT_TEST_ASSETS_ROOT_ENV_VAR] = str(ort_test_assets_root.resolve())
    qairt_sdk_root = get_qairt_sdk_root(args.qairt_sdk)
    docker_ccache_root = get_docker_ccache_root(args.docker_ccache_root)

    os.environ.setdefault("UV_CACHE_DIR", str(get_uv_cache_dir()))

    plan = Plan()

    if len(args.task) > 0:
        planner = plan_from_task_list if args.only else plan_from_dependencies
        plan = planner(
            args.task,
            DEFAULT_PYTHON,
            args.venv_path,
            args.config,
            args.target_py_version,
            ort_prebuilt_root,
            qairt_sdk_root,
            docker_ccache_root,
            args.build_nuget,
            args.build_archive,
            args.build_aar,
            args.use_qairt_api,
        )

    if args.skip is not None:
        for skip in args.skip:
            plan.skip(skip)

    if args.print_task_graph:
        print(TaskLibrary.to_dot(plan.steps))
        sys.exit(0)
    elif len(args.task) == 0:
        logging.error("At least one task or --print-task-graph is required.")
        sys.exit(1)

    if args.dry_run:
        plan.print()
    else:
        caught = None
        try:
            plan.run()
        except Exception as ex:
            caught = ex
        print()
        plan.print_report()
        print()
        uv_bin = args.venv_path / ("Scripts/uv.exe" if is_host_windows() else "bin/uv")
        if uv_bin.exists() and os.environ.get("ORT_BUILD_PRUNE_PACKAGES", "1") == "1":
            subprocess.run([str(uv_bin), "cache", "prune", "--ci"], check=False)
        if caught:
            raise caught


if __name__ == "__main__":
    run_self_test()
    build_and_test()
