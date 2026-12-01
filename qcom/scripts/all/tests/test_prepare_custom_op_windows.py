# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest
from prepare_custom_op_windows import TARGETS, prepare


@pytest.fixture
def artifacts(tmp_path):
    linux = tmp_path / "build/linux-x86_64/Release"
    package = linux / "custom_op"
    windows = tmp_path / "build/windows-arm64/Release"
    sdk = tmp_path / "sdk/2.52.0.261104"
    for directory in (package, windows, sdk / "lib/aarch64-windows-msvc"):
        directory.mkdir(parents=True)
    (package / "sdk-version.txt").write_text(sdk.name)
    (package / "op_packages/htp").mkdir(parents=True)
    (package / "op_packages/htp/libQnnMyAddOpPackage.so").write_text("Linux host library")
    (linux.parent / "qairt-sdk-path-Release.txt").write_text(str(sdk))
    # Windows PowerShell 5 stamps use UTF-16 and drive-letter paths.
    (windows.parent / "qairt-sdk-path-Release.txt").write_text("C:\\sdk\\" + sdk.name, encoding="utf-16")
    executable = bytearray(128)
    executable[:2] = b"MZ"
    struct.pack_into("<I", executable, 60, 64)
    executable[64:68] = b"PE\0\0"
    struct.pack_into("<H", executable, 68, 0xAA64)
    (windows / "onnxruntime_provider_test.exe").write_bytes(executable)
    for name in ("QnnHtp.dll", "QnnSystem.dll", "QnnHtpV73Stub.dll", "QnnHtpV81Stub.dll"):
        (sdk / "lib/aarch64-windows-msvc" / name).write_text("runtime")
    profile = package / "windows"
    profile.mkdir()
    (profile / "sdk-version.txt").write_text(sdk.name)
    (profile / "targets.json").write_text(json.dumps(TARGETS))
    for arch, target in TARGETS.items():
        context = profile / "contexts" / arch
        context.mkdir(parents=True)
        (context / "target.json").write_text(json.dumps(target))
        (context / "target.txt").write_text(":".join(str(target[k]) for k in ("htp_arch", "soc_model", "vtcm_mb")))
        for name in ("myadd_ctx.onnx", "myadd_qdq.onnx", "myadd_ctx_qnn.bin"):
            (context / name).write_text("context")
        skel_dir = linux / "custom_op/op_packages/htp" / f"hexagon-v{arch}"
        skel_dir.mkdir(parents=True)
        header = bytearray(20)
        header[:4] = b"\x7fELF"
        header[5] = 1
        struct.pack_into("<H", header, 18, 164)
        (skel_dir / "libQnnMyAddOpPackage.so").write_bytes(header)
        runtime = sdk / "lib" / f"hexagon-v{arch}" / "unsigned"
        runtime.mkdir(parents=True)
        for name in (f"libQnnHtpV{arch}Skel.so", f"libqnnhtpv{arch}.cat"):
            (runtime / name).write_text("runtime")
    return linux, windows, sdk


def test_stages_both_targets_without_a_linux_host_library(artifacts):
    linux, windows, sdk = artifacts
    destination = prepare(linux, windows, sdk)
    assert not (destination / "op_packages/htp/libQnnMyAddOpPackage.so").exists()
    manifest = json.loads((destination / "spike-inputs.json").read_text())
    assert manifest["targets"] == TARGETS
    assert manifest["sdk_version"] == sdk.name
    for arch in TARGETS:
        assert (destination / "contexts" / arch / "myadd_ctx_qnn.bin").is_file()
        assert (destination / "runtime" / arch / f"libqnnhtpv{arch}.cat").is_file()
        assert f"op_packages/htp/hexagon-v{arch}/libQnnMyAddOpPackage.so" in manifest["sha256"]
    assert (destination / "run_custom_op_tests.ps1").is_file()


@pytest.mark.parametrize("machine", [0x8664, 0xA641, 0xA64E])
def test_rejects_non_native_arm64_executable(artifacts, machine):
    linux, windows, sdk = artifacts
    executable = windows / "onnxruntime_provider_test.exe"
    data = bytearray(executable.read_bytes())
    struct.pack_into("<H", data, 68, machine)
    executable.write_bytes(data)
    with pytest.raises(ValueError, match="native ARM64"):
        prepare(linux, windows, sdk)


@pytest.mark.parametrize("failure", ["sdk", "profile_sdk", "target", "soc", "binary", "skel", "catalog"])
def test_invalid_handoff_preserves_previous_package(artifacts, failure):
    linux, windows, sdk = artifacts
    package = linux / "custom_op"
    previous = windows / "custom_op/previous.txt"
    previous.parent.mkdir()
    previous.write_text("previous")
    if failure == "sdk":
        (package / "sdk-version.txt").write_text("different")
    elif failure == "profile_sdk":
        (package / "windows/sdk-version.txt").write_text("different")
    elif failure == "soc":
        target = dict(TARGETS["81"], soc_model=87)
        (package / "windows/contexts/81/target.json").write_text(json.dumps(target))
    elif failure == "target":
        (package / "windows/contexts/81/target.txt").write_text("81:60:8")
    elif failure == "binary":
        (package / "windows/contexts/81/myadd_ctx_qnn.bin").unlink()
    elif failure == "skel":
        (linux / "custom_op/op_packages/htp/hexagon-v81/libQnnMyAddOpPackage.so").write_text("host library")
    else:
        (sdk / "lib/hexagon-v81/unsigned/libqnnhtpv81.cat").unlink()
    with pytest.raises(ValueError):
        prepare(linux, windows, sdk)
    assert previous.read_text() == "previous"


def test_vs_multi_config_layout(artifacts):
    linux, windows, sdk = artifacts
    nested = windows / "Release"
    nested.mkdir()
    shutil.move(windows / "onnxruntime_provider_test.exe", nested)
    assert prepare(linux, nested, sdk) == nested / "custom_op"


@pytest.mark.parametrize(
    ("report", "exit_code", "passes"),
    [
        (
            '<testsuites tests="1" failures="0" disabled="0"><testsuite><testcase name="UDO_AOT_LoadContext"/></testsuite></testsuites>',
            0,
            True,
        ),
        ('<testsuites tests="1"><testcase name="UDO_AOT_LoadContext"><skipped/></testcase></testsuites>', 0, False),
        ('<testsuites tests="0"/>', 0, False),
        ('<testsuites tests="1"><testcase name="UDO_AOT_LoadContext"><failure/></testcase></testsuites>', 0, False),
        ('<testsuites tests="1"><testcase name="different"/></testsuites>', 0, False),
        ('<testsuites tests="1"><testcase name="UDO_AOT_LoadContext"/></testsuites>', 42, False),
        ("malformed", 0, False),
    ],
)
def test_powershell_report_gate(tmp_path, report, exit_code, passes):
    pwsh = os.environ.get("CUSTOM_OP_TEST_PWSH") or shutil.which("pwsh")
    if not pwsh:
        pytest.skip("PowerShell is required to execute the Windows runner report gate")
    runner = tmp_path / "onnxruntime_provider_test.exe"
    runner.write_text(
        f"#!{sys.executable}\nimport sys\nfrom pathlib import Path\n"
        "path = next(arg.split('xml:', 1)[1] for arg in sys.argv if arg.startswith('--gtest_output='))\n"
        f"Path(path).write_text({report!r})\nsys.exit({exit_code})\n"
    )
    runner.chmod(0o755)
    script = Path(__file__).parents[1] / "custom_op/run_custom_op_tests.ps1"
    # Parse the complete script, then execute its real report gate independently
    # of the Windows-only signing and device steps.
    probe = tmp_path / "probe.ps1"
    probe.write_text(
        "param($Script, $Run)\n$ErrorActionPreference = 'Stop'\n"
        "$Tokens = $null; $Errors = $null\n"
        "$Ast = [Management.Automation.Language.Parser]::ParseFile($Script, [ref]$Tokens, [ref]$Errors)\n"
        "if ($Errors.Count) { throw ($Errors | Out-String) }\n"
        "$Function = $Ast.Find({param($Node) $Node -is [Management.Automation.Language.FunctionDefinitionAst] "
        "-and $Node.Name -eq 'Invoke-SpikeTest'}, $true)\n"
        "Invoke-Expression $Function.Extent.Text\n"
        "Invoke-SpikeTest 'QnnHTPUdoWindowsSpikeTests.UDO_AOT_LoadContext' (Join-Path $Run 'report.xml')\n"
    )
    result = subprocess.run(
        [pwsh, "-NoProfile", "-File", str(probe), str(script), str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode == 0) == passes, result.stdout + result.stderr


def test_windows_profiles_differ_from_android():
    assert TARGETS["73"] == {"htp_arch": 73, "soc_model": 60, "vtcm_mb": 8}
    assert TARGETS["81"] == {"htp_arch": 81, "soc_model": 88, "vtcm_mb": 8}
    android = json.loads(Path(__file__).parents[1].joinpath("custom_op_targets.json").read_text())
    assert android["81"]["soc_model"] == 87


def test_rejects_android_profile_for_windows_staging(artifacts):
    linux, windows, sdk = artifacts
    profile = linux / "custom_op/windows"
    targets = json.loads((profile / "targets.json").read_text())
    targets["81"]["soc_model"] = 87
    (profile / "targets.json").write_text(json.dumps(targets))
    with pytest.raises(ValueError, match="Windows target profiles"):
        prepare(linux, windows, sdk)


@pytest.mark.parametrize(
    "actual,expected,passes",
    [
        ("73:60:8", "73:60:8", True),
        ("81:88:8", "81:88:8", True),
        ("73:2147483647:8", "73:60:8", True),
        ("81:2147483647:8", "81:88:8", True),
        ("81:87:8", "81:88:8", False),
        ("81:0:8", "81:88:8", False),
        ("73:2147483647:8", "81:88:8", False),
        ("81:2147483647:4", "81:88:8", False),
        ("81:88", "81:88:8", False),
    ],
)
def test_powershell_target_gate(tmp_path, actual, expected, passes):
    pwsh = os.environ.get("CUSTOM_OP_TEST_PWSH") or shutil.which("pwsh")
    if not pwsh:
        pytest.skip("PowerShell is required to execute the Windows target gate")
    script = Path(__file__).parents[1] / "custom_op/run_custom_op_tests.ps1"
    probe = tmp_path / "probe.ps1"
    probe.write_text(
        "param($Script, $Actual, $Expected)\n$ErrorActionPreference = 'Stop'\n"
        "$Tokens = $null; $Errors = $null\n"
        "$Ast = [Management.Automation.Language.Parser]::ParseFile($Script, [ref]$Tokens, [ref]$Errors)\n"
        "if ($Errors.Count) { throw ($Errors | Out-String) }\n"
        "$Function = $Ast.Find({param($Node) $Node -is [Management.Automation.Language.FunctionDefinitionAst] "
        "-and $Node.Name -eq 'Test-SpikeTarget'}, $true)\n"
        "Invoke-Expression $Function.Extent.Text\n"
        "if (-not (Test-SpikeTarget $Actual $Expected)) { exit 1 }\n"
    )
    result = subprocess.run(
        [pwsh, "-NoProfile", "-File", str(probe), str(script), actual, expected],
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode == 0) == passes, result.stdout + result.stderr
