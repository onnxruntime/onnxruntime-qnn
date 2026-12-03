# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Exercise cohort selection without scheduling QDC jobs or connecting devices."""

import argparse
import ast
import json
import logging
import shutil
import sys
import time
import zipfile
from enum import Enum
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "qcom"))

from ep_build.tasks.build import QdcTestsTask  # noqa: E402


def load_classes(path, names, namespace):
    body = ast.parse("from __future__ import annotations").body
    body.extend(
        node for node in ast.parse(path.read_text()).body if isinstance(node, ast.ClassDef) and node.name in names
    )
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


@pytest.fixture
def qdc_cli():
    namespace = dict(
        argparse=argparse,
        logging=logging,
        Path=Path,
        Enum=Enum,
        time=time,
        shutil=shutil,
        zipfile=zipfile,
        REPO_ROOT=REPO,
    )
    return SimpleNamespace(
        **load_classes(REPO / "qcom/scripts/all/qdc_runner.py", {"RunnerCli", "Platform"}, namespace)
    )


def test_required_linux_cohort_requires_explicit_device(qdc_cli, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["qdc_runner.py", "--qdc-qli-custom-op-htp-arch", "73"])
    with pytest.raises(ValueError, match="explicit supported device"):
        qdc_cli.RunnerCli()


@pytest.mark.parametrize("arch", [73, 75, 79, 81])
def test_supported_device_selection_reaches_appium_payload(qdc_cli, monkeypatch, tmp_path, arch):
    monkeypatch.setattr(
        sys, "argv", ["qdc_runner.py", "--qdc-qli-id", "test-device", "--qdc-qli-custom-op-htp-arch", str(arch)]
    )
    cli = qdc_cli.RunnerCli()
    assert cli.qdc_qli_id == "test-device"
    source = tmp_path / "input.zip"
    with zipfile.ZipFile(source, "w"):
        pass
    output = tmp_path / "output"
    output.mkdir()
    archive = cli._RunnerCli__append_package(
        source, output, None, qdc_cli.Platform.QUALCOMM_LINUX, custom_op_htp_arch=cli.qli_custom_op_htp_arch
    )
    with zipfile.ZipFile(archive) as package:
        config_text = package.read("test_config.jsonc").decode()
        config = json.loads("\n".join(line for line in config_text.splitlines() if not line.lstrip().startswith("//")))
    assert config["custom_op_htp_arch"] == arch
    assert config["build_target"] == "linux-aarch64_oe_gcc11_2"


@pytest.fixture
def appium_case(tmp_path):
    config = SimpleNamespace(
        build_target="linux-aarch64_oe_gcc11_2",
        custom_op_htp_arch=None,
        host_build_root=str(tmp_path),
        device_build_root="/tests",
    )
    namespace = dict(
        CONFIG=config,
        pytest=pytest,
        Path=Path,
        PurePosixPath=PurePosixPath,
        TestBase=object,
        CTEST_PLAN=SimpleNamespace(tests={}, names=[]),
        MODEL_TEST_DEFINITIONS=[],
        MODEL_TEST_IDS=[],
    )
    case = load_classes(REPO / "qcom/scripts/linux/appium/tests/test_ort.py", {"TestOrt"}, namespace)["TestOrt"]()
    case._TestOrt__get_test_cmd = Mock(side_effect=lambda command: command)
    case._TestOrt__assert_passes = Mock()
    return case, config


def test_default_qli_cohort_does_not_require_custom_op(appium_case):
    case, _ = appium_case
    with pytest.raises(pytest.skip.Exception, match="explicitly selected"):
        case.test_custom_op()
    case._TestOrt__assert_passes.assert_not_called()


def test_selected_cohort_requires_fixture_and_execution(appium_case, tmp_path):
    case, config = appium_case
    config.custom_op_htp_arch = 73
    with pytest.raises(AssertionError, match="must contain"):
        case.test_custom_op()
    script = tmp_path / "custom_op/run_custom_op_tests.sh"
    script.parent.mkdir()
    script.touch()
    case.test_custom_op()
    case._TestOrt__assert_passes.assert_called_once_with(
        ["env", "ORT_QNN_UDO_REQUIRED_HTP_ARCH=73", "sh", "/tests/custom_op/run_custom_op_tests.sh"]
    )


def test_v68_cannot_be_selected_as_required_cohort(appium_case):
    case, config = appium_case
    config.custom_op_htp_arch = 68
    with pytest.raises(AssertionError, match="Unsupported"):
        case.test_custom_op()


@pytest.mark.parametrize("device,arch", [(None, None), ("test-device", "73"), (None, "73"), ("test-device", "68")])
def test_wrapper_routes_only_explicit_supported_cohort(monkeypatch, device, arch):
    monkeypatch.setenv("QDC_API_TOKEN", "test-token")
    for name, value in [("QDC_QLI_CUSTOM_OP_DEVICE_ID", device), ("QDC_QLI_CUSTOM_OP_HTP_ARCH", arch)]:
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    if (device or arch) and (not device or arch not in ("73", "75", "79", "81")):
        with pytest.raises(ValueError, match="Select"):
            QdcTestsTask(None, None, ["qualcomm_linux"])
        return
    task = QdcTestsTask(None, None, ["qualcomm_linux"])
    commands = task.executables_and_args
    command = (commands() if callable(commands) else commands)[0]
    assert ("--qdc-qli-custom-op-htp-arch" in command) == bool(arch)
    if arch:
        assert command[command.index("--qdc-qli-id") + 1] == device
        assert command[command.index("--qdc-qli-custom-op-htp-arch") + 1] == arch
