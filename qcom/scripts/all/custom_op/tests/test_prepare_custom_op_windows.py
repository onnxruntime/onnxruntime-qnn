# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest
from custom_op.prepare_custom_op_windows import TARGETS, prepare
from qairt_sdk_identity import sdk_identity


@pytest.fixture
def artifacts(tmp_path):
    linux = tmp_path / "build/linux-x86_64/Release"
    package = linux / "custom_op"
    windows = tmp_path / "build/windows-arm64/Release"
    sdk = tmp_path / "sdk/2.52.0.261104"
    for directory in (package, windows, sdk / "lib/aarch64-windows-msvc"):
        directory.mkdir(parents=True)
    (sdk / "sdk.yaml").write_text("version: 2.52.0\nbuild_id: 261104115025\n")
    identity = json.dumps(sdk_identity(sdk))
    (package / "sdk-identity.json").write_text(identity)
    (linux.parent / "qairt-sdk-identity-Release.json").write_text(identity)
    (package / "op_packages/htp").mkdir(parents=True)
    (package / "op_packages/htp/libQnnMyAddOpPackage.so").write_text("Linux host library")
    (linux.parent / "qairt-sdk-path-Release.txt").write_text(str(sdk))
    (windows.parent / "qairt-sdk-identity-Release.json").write_text(identity)
    executable = bytearray(128)
    executable[:2] = b"MZ"
    struct.pack_into("<I", executable, 60, 64)
    executable[64:68] = b"PE\0\0"
    struct.pack_into("<H", executable, 68, 0xAA64)
    (windows / "onnxruntime_provider_test.exe").write_bytes(executable)
    for name in ("onnxruntime.dll", "onnxruntime_providers_qnn.dll", "vcruntime140_1.dll"):
        (windows / name).write_text("Windows binary " + name)
    for name in ("QnnHtp.dll", "QnnSystem.dll", "QnnHtpV73Stub.dll", "QnnHtpV81Stub.dll"):
        (sdk / "lib/aarch64-windows-msvc" / name).write_text("runtime")
    profile = linux / "custom_op_windows_contexts"
    profile.mkdir()
    (profile / "sdk-identity.json").write_text(identity)
    for arch, target in TARGETS.items():
        context = profile / arch
        context.mkdir(parents=True)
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
    manifest = json.loads((destination / "aot-inputs.json").read_text())
    assert manifest["targets"] == TARGETS
    assert manifest["sdk_version"] == sdk.name
    for arch in TARGETS:
        assert (destination / "contexts" / arch / "myadd_ctx_qnn.bin").is_file()
        assert (destination / "runtime" / arch / f"libqnnhtpv{arch}.cat").is_file()
        assert f"op_packages/htp/hexagon-v{arch}/libQnnMyAddOpPackage.so" in manifest["sha256"]
    for name in (
        "onnxruntime_provider_test.exe",
        "onnxruntime.dll",
        "onnxruntime_providers_qnn.dll",
        "vcruntime140_1.dll",
    ):
        source = windows / name
        staged = destination / "binaries" / name
        assert staged.read_bytes() == source.read_bytes()
        assert manifest["sha256"][f"binaries/{name}"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert (destination / "run_custom_op_tests.ps1").is_file()


def test_stages_explicit_test_output_directory(artifacts, tmp_path):
    linux, windows, sdk = artifacts
    contexts = tmp_path / "validated-contexts"
    shutil.move(linux / "custom_op_windows_contexts", contexts)
    assert prepare(linux, windows, sdk, contexts) == windows / "custom_op"


@pytest.mark.parametrize("machine", [0x8664, 0xA641, 0xA64E])
def test_rejects_non_native_arm64_executable(artifacts, machine):
    linux, windows, sdk = artifacts
    executable = windows / "onnxruntime_provider_test.exe"
    data = bytearray(executable.read_bytes())
    struct.pack_into("<H", data, 68, machine)
    executable.write_bytes(data)
    with pytest.raises(ValueError, match="native ARM64"):
        prepare(linux, windows, sdk)


@pytest.mark.parametrize("failure", ["sdk", "context_sdk", "target", "soc", "binary", "skel", "catalog"])
def test_invalid_handoff_preserves_previous_package(artifacts, failure):
    linux, windows, sdk = artifacts
    package = linux / "custom_op"
    previous = windows / "custom_op/previous.txt"
    previous.parent.mkdir()
    previous.write_text("previous")
    if failure == "sdk":
        (package / "sdk-identity.json").write_text("{}")
    elif failure == "context_sdk":
        (linux / "custom_op_windows_contexts/sdk-identity.json").write_text("{}")
    elif failure == "soc":
        (linux / "custom_op_windows_contexts/81/target.txt").write_text("81:87:8")
    elif failure == "target":
        (linux / "custom_op_windows_contexts/81/target.txt").write_text("81:60:8")
    elif failure == "binary":
        (linux / "custom_op_windows_contexts/81/myadd_ctx_qnn.bin").unlink()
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
    for binary in windows.iterdir():
        if binary.is_file():
            shutil.move(binary, nested / binary.name)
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
    script = Path(__file__).parents[1] / "run_custom_op_tests.ps1"
    # Parse the complete script, then execute its real report gate independently
    # of the Windows-only signing and device steps.
    probe = tmp_path / "probe.ps1"
    probe.write_text(
        "param($Script, $Run)\n$ErrorActionPreference = 'Stop'\n"
        "$Tokens = $null; $Errors = $null\n"
        "$Ast = [Management.Automation.Language.Parser]::ParseFile($Script, [ref]$Tokens, [ref]$Errors)\n"
        "if ($Errors.Count) { throw ($Errors | Out-String) }\n"
        "$Function = $Ast.Find({param($Node) $Node -is [Management.Automation.Language.FunctionDefinitionAst] "
        "-and $Node.Name -eq 'Invoke-CustomOpTest'}, $true)\n"
        "Invoke-Expression $Function.Extent.Text\n"
        "Invoke-CustomOpTest 'QnnHTPUdoWindowsAotTests.UDO_AOT_LoadContext' (Join-Path $Run 'report.xml')\n"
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
    (linux / "custom_op_windows_contexts/81/target.txt").write_text("81:87:8")
    with pytest.raises(ValueError, match="WoS target metadata"):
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
    script = Path(__file__).parents[1] / "run_custom_op_tests.ps1"
    probe = tmp_path / "probe.ps1"
    probe.write_text(
        "param($Script, $Actual, $Expected)\n$ErrorActionPreference = 'Stop'\n"
        "$Tokens = $null; $Errors = $null\n"
        "$Ast = [Management.Automation.Language.Parser]::ParseFile($Script, [ref]$Tokens, [ref]$Errors)\n"
        "if ($Errors.Count) { throw ($Errors | Out-String) }\n"
        "$Function = $Ast.Find({param($Node) $Node -is [Management.Automation.Language.FunctionDefinitionAst] "
        "-and $Node.Name -eq 'Test-CustomOpTarget'}, $true)\n"
        "Invoke-Expression $Function.Extent.Text\n"
        "if (-not (Test-CustomOpTarget $Actual $Expected)) { exit 1 }\n"
    )
    result = subprocess.run(
        [pwsh, "-NoProfile", "-File", str(probe), str(script), actual, expected],
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode == 0) == passes, result.stdout + result.stderr


@pytest.mark.parametrize("failure", ["missing-identity", "same-name-sdk", "missing-provider"])
def test_rejects_unverified_windows_build_without_replacing_package(artifacts, tmp_path, failure):
    linux, windows, sdk = artifacts
    previous = windows / "custom_op/previous.txt"
    previous.parent.mkdir()
    previous.write_text("preserve")
    stamp = windows.parent / "qairt-sdk-identity-Release.json"
    if failure == "missing-identity":
        stamp.unlink()
        # A legacy same-name SDK path stamp must no longer qualify the build.
        (windows.parent / "qairt-sdk-path-Release.txt").write_text(str(sdk))
    elif failure == "same-name-sdk":
        other_sdk = tmp_path / "other-sdk" / sdk.name
        other_sdk.mkdir(parents=True)
        (other_sdk / "sdk.yaml").write_text("version: 2.52.0\nbuild_id: different\n")
        stamp.write_text(json.dumps(sdk_identity(other_sdk)))
    else:
        (windows / "onnxruntime_providers_qnn.dll").unlink()
    with pytest.raises(ValueError, match="identity|artifact"):
        prepare(linux, windows, sdk)
    assert previous.read_text() == "preserve"


@pytest.mark.parametrize(
    "change",
    [
        None,
        "live-build",
        "executable",
        "ort",
        "provider",
        "missing-binary",
        "unlisted-runtime",
        "unlisted-context",
        "runtime",
        "dsp",
        "context",
        "missing-runtime",
    ],
)
def test_powershell_executes_only_verified_snapshot(artifacts, tmp_path, change):
    pwsh = os.environ.get("CUSTOM_OP_TEST_PWSH") or shutil.which("pwsh")
    if not pwsh:
        pytest.skip("PowerShell is required to execute the Windows staging gate")
    linux, windows, sdk = artifacts
    # The selected SDK runtime must override the Windows build copy.
    (windows / "QnnHtp.dll").write_text("Windows build runtime copy")
    nested = linux / "custom_op_windows_contexts/73/nested/metadata.txt"
    nested.parent.mkdir()
    nested.write_text("validated nested context metadata")
    package = prepare(linux, windows, sdk)
    binary_names = {
        "executable": "onnxruntime_provider_test.exe",
        "ort": "onnxruntime.dll",
        "provider": "onnxruntime_providers_qnn.dll",
        "missing-binary": "onnxruntime_provider_test.exe",
    }
    if change == "live-build":
        for name in ("onnxruntime_provider_test.exe", "onnxruntime.dll", "onnxruntime_providers_qnn.dll"):
            (windows / name).write_text("replaced live binary")
        (windows / "extra.dll").write_text("untracked DLL")
        (package / "binaries/extra.dll").write_text("untracked staged DLL")
    elif change == "unlisted-runtime":
        (package / "runtime/73/onnxruntime_providers_qnn.dll").write_text("unlisted DLL replacement")
        (package / "runtime/73/extra.dll").write_text("unlisted runtime file")
    elif change == "unlisted-context":
        (package / "contexts/73/nested/extra.bin").write_text("unlisted context file")
    elif change in ("runtime", "dsp", "context", "missing-runtime"):
        relative = {
            "runtime": "runtime/73/QnnHtp.dll",
            "dsp": "op_packages/htp/hexagon-v73/libQnnMyAddOpPackage.so",
            "context": "contexts/73/myadd_ctx.onnx",
            "missing-runtime": "runtime/73/QnnHtp.dll",
        }[change]
        if change == "missing-runtime":
            (package / relative).unlink()
        else:
            (package / relative).write_text("changed staged artifact")
    elif change in binary_names:
        binary = package / "binaries" / binary_names[change]
        if change == "missing-binary":
            binary.unlink()
        else:
            binary.write_text("replaced staged binary")
    script = Path(__file__).parents[1] / "run_custom_op_tests.ps1"
    run = tmp_path / "isolated-run"
    probe = tmp_path / "stage.ps1"
    probe.write_text(
        "param($Script, $Package, $Run)\n$ErrorActionPreference = 'Stop'\n"
        "$Tokens = $null; $Errors = $null\n"
        "$Ast = [Management.Automation.Language.Parser]::ParseFile($Script, [ref]$Tokens, [ref]$Errors)\n"
        "if ($Errors.Count) { throw ($Errors | Out-String) }\n"
        "$Function = $Ast.Find({param($Node) $Node -is [Management.Automation.Language.FunctionDefinitionAst] "
        "-and $Node.Name -eq 'Initialize-CustomOpRun'}, $true)\n"
        "Invoke-Expression $Function.Extent.Text\n"
        "$Inputs = Get-Content -Raw (Join-Path $Package 'aot-inputs.json') | ConvertFrom-Json\n"
        "Initialize-CustomOpRun $Inputs $Run 73\n"
    )
    result = subprocess.run(
        [pwsh, "-NoProfile", "-File", str(probe), str(script), str(package), str(run)],
        capture_output=True,
        text=True,
        check=False,
    )
    passes = change in (None, "live-build", "unlisted-runtime", "unlisted-context")
    assert (result.returncode == 0) == passes, result.stdout + result.stderr
    if passes:
        manifest = json.loads((package / "aot-inputs.json").read_text())
        for name in (
            "onnxruntime_provider_test.exe",
            "onnxruntime.dll",
            "onnxruntime_providers_qnn.dll",
            "vcruntime140_1.dll",
        ):
            assert hashlib.sha256((run / name).read_bytes()).hexdigest() == manifest["sha256"][f"binaries/{name}"]
        assert not (run / "extra.dll").exists()
        assert not (run / "context/nested/extra.bin").exists()
        assert (run / "context/nested/metadata.txt").read_text() == "validated nested context metadata"
        assert (
            hashlib.sha256((run / "QnnHtp.dll").read_bytes()).hexdigest() == manifest["sha256"]["runtime/73/QnnHtp.dll"]
        )
        assert (
            hashlib.sha256((run / "libQnnMyAddOpPackage.so").read_bytes()).hexdigest()
            == manifest["sha256"]["op_packages/htp/hexagon-v73/libQnnMyAddOpPackage.so"]
        )
        assert not (run / "QnnHtpV81Stub.dll").exists()
        for relative, expected in manifest["sha256"].items():
            if relative.startswith("contexts/73/"):
                assert (
                    hashlib.sha256((run / "context" / relative.removeprefix("contexts/73/")).read_bytes()).hexdigest()
                    == expected
                )
    else:
        assert "AOT input changed after staging" in result.stderr
        assert not run.exists()


@pytest.mark.parametrize("mode", ["success", "build-failure", "configure-only"])
def test_windows_wrapper_records_identity_only_after_successful_build(artifacts, tmp_path, mode):
    pwsh = os.environ.get("CUSTOM_OP_TEST_PWSH") or shutil.which("pwsh")
    if not pwsh:
        pytest.skip("PowerShell is required to exercise Windows build identity recording")
    _, windows, sdk = artifacts
    repo = tmp_path / "repo"
    deps = repo / "qcom/scripts/all/fetch_cmake_deps.py"
    deps.parent.mkdir(parents=True)
    deps.write_text("# fixture: no dependencies to fetch\n")
    build = repo / "build.bat"
    build.write_text(
        f"#!{sys.executable}\nimport sys\n"
        f"sys.exit(23 if '--build' in sys.argv and {mode == 'build-failure'!r} else 0)\n"
    )
    build.chmod(0o755)
    stamp = windows.parent / "qairt-sdk-identity-Release.json"
    stamp.write_text("old identity")
    ort_stamp = windows.parent / "ort-build-identity-Release.txt"
    ort_stamp.write_text("old ORT identity")
    script = Path(__file__).parents[3] / "windows/build.ps1"
    identity_tool = Path(__file__).parents[2] / "qairt_sdk_identity.py"
    probe = tmp_path / "build-probe.ps1"
    probe.write_text(
        "param($Script, $RepoRoot, $BuildDir, $QairtSdkRoot, $SdkIdentityTool, $Python, $Mode)\n"
        "$ErrorActionPreference = 'Stop'\n$Config = 'Release'\n"
        "$SdkIdentityFile = Join-Path $BuildDir 'qairt-sdk-identity-Release.json'\n"
        "$OrtIdentityFile = Join-Path $BuildDir 'ort-build-identity-Release.txt'\n"
        "$OrtBuildIdentity = 'current ORT identity'\n"
        "$BuildVEnv = $RepoRoot\n$CMakeGenerator = 'Ninja'\n$BuildNuget = $false\n"
        "$GenerateBuild = $Mode -eq 'configure-only'\n$DoBuild = -not $GenerateBuild\n"
        "function python.exe {\n"
        "  if ($args[0] -eq '-m') { return }\n"
        "  $Normalized = @($args | ForEach-Object { ([string]$_).Replace('\\', '/') })\n"
        "  & $Python @Normalized\n$global:LASTEXITCODE = $LASTEXITCODE\n}\n"
        "function uv.exe {}\n"
        "function Use-PyVenv($PyVenv, [scriptblock]$Code) { & $Code }\n"
        "function Assert-Success {\n"
        "  param([Parameter(Position=0)][scriptblock]$Code, [string]$ErrorMessage)\n"
        "  & $Code\nif ($LASTEXITCODE -ne 0) { throw $ErrorMessage }\n}\n"
        "$Tokens = $null; $Errors = $null\n"
        "$Ast = [Management.Automation.Language.Parser]::ParseFile($Script, [ref]$Tokens, [ref]$Errors)\n"
        "if ($Errors.Count) { throw ($Errors | Out-String) }\n"
        "$Block = $Ast.Find({param($Node) $Node -is [Management.Automation.Language.IfStatementAst] "
        "-and $Node.Clauses[0].Item1.Extent.Text -eq '$GenerateBuild -or $DoBuild'}, $true)\n"
        "if (-not $Block) { throw 'Build block not found' }\n"
        "Invoke-Expression $Block.Extent.Text\n"
    )
    result = subprocess.run(
        [
            pwsh,
            "-NoProfile",
            "-File",
            str(probe),
            str(script),
            str(repo),
            str(windows.parent),
            str(sdk),
            str(identity_tool),
            sys.executable,
            mode,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode == 0) == (mode != "build-failure"), result.stdout + result.stderr
    if mode == "build-failure":
        assert not ort_stamp.exists()
    else:
        assert ort_stamp.read_text().strip() == "current ORT identity"
    if mode == "success":
        assert json.loads(stamp.read_text()) == sdk_identity(sdk)
    else:
        assert not stamp.exists()


@pytest.mark.parametrize("mode", ["signed", "empty", "missing", "descriptor-only"])
def test_powershell_external_signing_artifacts(tmp_path, mode):
    pwsh = os.environ.get("CUSTOM_OP_TEST_PWSH") or shutil.which("pwsh")
    if not pwsh:
        pytest.skip("PowerShell is required to execute the signing artifact gate")
    artifacts = tmp_path / "signing"
    run = tmp_path / "run"
    run.mkdir()
    if mode != "missing":
        artifacts.mkdir()
    if mode in ("signed", "descriptor-only"):
        (artifacts / "package.inf").write_text("descriptor")
    if mode == "signed":
        (artifacts / "package.cat").write_text("catalog")
        (artifacts / "unrelated-script.ps1").write_text("throw 'must not execute'")
        (artifacts / "onnxruntime.dll").write_text("must not copy")
    script = Path(__file__).parents[1] / "run_custom_op_tests.ps1"
    probe = tmp_path / "signing.ps1"
    probe.write_text(
        "param($Script, $Directory, $Run)\n$ErrorActionPreference = 'Stop'\n"
        "$Tokens = $null; $Errors = $null\n"
        "$Ast = [Management.Automation.Language.Parser]::ParseFile($Script, [ref]$Tokens, [ref]$Errors)\n"
        "if ($Errors.Count) { throw ($Errors | Out-String) }\n"
        "$Function = $Ast.Find({param($Node) $Node -is [Management.Automation.Language.FunctionDefinitionAst] "
        "-and $Node.Name -eq 'Copy-SigningArtifacts'}, $true)\n"
        "Invoke-Expression $Function.Extent.Text\n"
        "Copy-SigningArtifacts $Directory $Run\n"
    )
    result = subprocess.run(
        [pwsh, "-NoProfile", "-File", str(probe), str(script), str(artifacts), str(run)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode == 0) == (mode == "signed"), result.stdout + result.stderr
    if mode == "signed":
        assert {p.name for p in run.iterdir()} == {"package.cat", "package.inf"}
    else:
        assert not list(run.iterdir())


@pytest.mark.parametrize("legacy_results", [False, True])
def test_restage_preserves_acceptance_evidence(artifacts, legacy_results):
    linux, windows, sdk = artifacts
    package = prepare(linux, windows, sdk)
    results = (package if legacy_results else windows) / "aot-results-previous"
    results.mkdir()
    for name in ("aot-result.json", "load.results.xml", "load.results.xml.log"):
        (results / name).write_text("acceptance evidence")
    before = {p.name: p.read_bytes() for p in results.iterdir()}
    if legacy_results:
        manifest = (package / "aot-inputs.json").read_bytes()
        with pytest.raises(ValueError, match="acceptance results"):
            prepare(linux, windows, sdk)
        assert (package / "aot-inputs.json").read_bytes() == manifest
    else:
        assert prepare(linux, windows, sdk) == package
    assert {p.name: p.read_bytes() for p in results.iterdir()} == before


@pytest.mark.parametrize("matches", [False, True])
def test_windows_sdk_change_invalidates_configuration_outputs(tmp_path, matches):
    pwsh = os.environ.get("CUSTOM_OP_TEST_PWSH") or shutil.which("pwsh")
    if not pwsh:
        pytest.skip("PowerShell is required to exercise Windows SDK invalidation")
    build = tmp_path / "build"
    output = build / "Release"
    output.mkdir(parents=True)
    (output / "QnnHtp.dll").write_text("old runtime")
    stamp = build / "qairt-sdk-identity-Release.json"
    stamp.write_text("old identity")
    script = Path(__file__).parents[3] / "windows/build.ps1"
    probe = tmp_path / "sdk-change.ps1"
    probe.write_text(
        "param($Script, $BuildDir, [int]$CheckExit)\n$ErrorActionPreference = 'Stop'\n"
        "$Mode = 'build'; $Config = 'Release'; $Update = $false\n"
        "$SdkIdentityTool = 'unused'; $QairtSdkRoot = 'unused'\n"
        "$SdkIdentityFile = Join-Path $BuildDir 'qairt-sdk-identity-Release.json'\n"
        "function python.exe { $global:LASTEXITCODE = $CheckExit }\n"
        "$Tokens = $null; $Errors = $null\n"
        "$Ast = [Management.Automation.Language.Parser]::ParseFile($Script, [ref]$Tokens, [ref]$Errors)\n"
        "if ($Errors.Count) { throw ($Errors | Out-String) }\n"
        "$Block = $Ast.Find({param($Node) $Node -is [Management.Automation.Language.IfStatementAst] "
        "-and $Node.Clauses[0].Item1.Extent.Text -eq '$Mode -eq \"build\"' "
        "-and $Node.Extent.Text.Contains('--check-build')}, $true)\n"
        "if (-not $Block) { throw 'SDK check block not found' }\n"
        "Invoke-Expression $Block.Extent.Text\n"
        "if ($Update -ne ($CheckExit -ne 0)) { throw 'Incorrect update decision' }\n"
    )
    result = subprocess.run(
        [pwsh, "-NoProfile", "-File", str(probe), str(script), str(build), "0" if matches else "1"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert output.exists() == matches
    assert stamp.exists() == matches
