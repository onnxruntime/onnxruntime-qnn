# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from prepare_custom_op import prepare
from qairt_sdk_identity import sdk_identity

TARGETS = Path(__file__).parents[1] / "custom_op_targets.json"


@pytest.fixture
def producer(tmp_path: Path) -> tuple[Path, Path]:
    build = tmp_path / "build/linux-x86_64/Release"
    build.mkdir(parents=True)
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    (sdk / "sdk.yaml").write_text("version: 2.52.0\nbuild_id: 261104115025\n")
    (build.parent / "qairt-sdk-identity-Release.json").write_text(json.dumps(sdk_identity(sdk)))
    targets = json.loads(TARGETS.read_text())
    for relative in ["libQnnMyAddOpPackage.so", *[f"hexagon-v{arch}/libQnnMyAddOpPackage.so" for arch in targets]]:
        library = build / "custom_op/op_packages/htp" / relative
        library.parent.mkdir(parents=True, exist_ok=True)
        library.write_text("built package")
    return build, sdk


@pytest.mark.parametrize("invalid", [None, "sdk", "package"])
def test_archive_preparation_packages_assets_without_running_tests(producer, invalid):
    build, sdk = producer
    package = build / "custom_op"
    # Packaging must work without a provider test executable on either target.
    assert not (build / "onnxruntime_provider_test").exists()
    context = package / "contexts/81/stale.bin"
    context.parent.mkdir(parents=True)
    context.write_text("old test output")
    if invalid == "sdk":
        (sdk / "sdk.yaml").write_text("different SDK")
    elif invalid == "package":
        (package / "op_packages/htp/hexagon-v81/libQnnMyAddOpPackage.so").unlink()
    if invalid:
        with pytest.raises(ValueError):
            prepare(build, TARGETS, sdk)
        assert context.exists()
    else:
        prepare(build, TARGETS, sdk)
        assert (package / "run_custom_op_tests.sh").is_file()
        assert json.loads((package / "sdk-identity.json").read_text()) == sdk_identity(sdk)
        assert (package / "targets/81.txt").read_text().strip() == "81:87:8"
        assert not (package / "contexts").exists()


@pytest.mark.parametrize("sdk_path", ["/ort_caches/qairt", "/ort_caches/tools/qairt-release"])
def test_packaging_accepts_same_sdk_across_mount_paths(producer, sdk_path):
    build, sdk = producer
    (build.parent / "qairt-sdk-path-Release.txt").write_text(sdk_path)
    prepare(build, TARGETS, sdk)
    assert json.loads((build / "custom_op/sdk-identity.json").read_text()) == sdk_identity(sdk)


@pytest.mark.parametrize("report", ["<testcase><skipped/></testcase>", '<testsuites tests="0"/>'])
def test_packaged_runner_rejects_skips_and_empty_suites(tmp_path, report):
    package = tmp_path / "custom_op"
    package.mkdir()
    (package / "targets").mkdir()
    (package / "targets/73.txt").write_text("73:60:8")
    script = package / "run_custom_op_tests.sh"
    shutil.copyfile(TARGETS.parent / "custom_op/run_custom_op_tests.sh", script)
    runner = tmp_path / "onnxruntime_provider_test"
    runner.write_text(
        f"#!{sys.executable}\n"
        "import sys\nfrom pathlib import Path\n"
        "report = next(arg.split('xml:', 1)[1] for arg in sys.argv if arg.startswith('--gtest_output='))\n"
        f"Path(report).write_text({report!r})\n"
    )
    runner.chmod(0o755)
    result = subprocess.run(["sh", str(script)], capture_output=True, text=True, check=False)
    assert result.returncode != 0


@pytest.mark.parametrize("native_linux", [False, True])
@pytest.mark.parametrize("arch,soc", [(75, 57), (79, 69), (81, 87)])
@pytest.mark.parametrize("required_arch", [None, 75, 68])
def test_packaged_device_runner_selects_queried_device_target(
    tmp_path, monkeypatch, arch, soc, native_linux, required_arch
):
    package = tmp_path / "custom_op"
    package.mkdir()
    (package / "sdk-identity.json").write_text("{}")
    if native_linux:
        context = tmp_path / f"custom_op_contexts/{arch}"
        context.mkdir(parents=True)
        (context / "target.txt").write_text(f"{arch}:{soc}:8\n")
        (context.parent / "sdk-identity.json").write_text("{}")
    script = package / "run_custom_op_tests.sh"
    shutil.copyfile(TARGETS.parent / "custom_op/run_custom_op_tests.sh", script)
    tools = tmp_path / "tools"
    tools.mkdir()
    uname = tools / "uname"
    uname.write_text('#!/bin/sh\nif [ "$1" = "-s" ]; then echo Linux; else echo aarch64; fi\n')
    uname.chmod(0o755)
    getprop = tools / "getprop"
    getprop.write_text("#!/bin/sh\n" + ("echo 35\n" if not native_linux else "exit 0\n"))
    if native_linux:
        (package / "runtime").mkdir()
        (package / "runtime/libQnnHtp.so").write_text("runtime")
    getprop.chmod(0o755)
    runner = tmp_path / "onnxruntime_provider_test"
    runner.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\nfrom pathlib import Path\n"
        "name = next(arg.split('=', 1)[1] for arg in sys.argv if arg.startswith('--gtest_filter='))\n"
        "report = next(arg.split('xml:', 1)[1] for arg in sys.argv if arg.startswith('--gtest_output='))\n"
        "if 'QueryTarget' in name:\n"
        f"    (Path(os.environ['ORT_QNN_UDO_CONTEXT_DIR']) / 'custom_op_device_target.txt').write_text('{arch}:{soc}:8')\n"
        "with Path('calls.jsonl').open('a') as stream:\n"
        "    stream.write(json.dumps({'name': name, 'target': os.environ.get('ORT_QNN_UDO_CONTEXT_TARGET')}) + '\\n')\n"
        'Path(report).write_text(\'<testsuites tests="1"><testcase name="pass"/></testsuites>\')\n'
    )
    runner.chmod(0o644 if native_linux else 0o755)
    monkeypatch.setenv("PATH", str(tools) + os.pathsep + os.environ["PATH"])
    if required_arch is not None:
        monkeypatch.setenv("ORT_QNN_UDO_REQUIRED_HTP_ARCH", str(required_arch))
    else:
        monkeypatch.delenv("ORT_QNN_UDO_REQUIRED_HTP_ARCH", raising=False)
    result = subprocess.run(["sh", str(script)], capture_output=True, text=True, check=False)
    if required_arch is not None and required_arch != arch:
        assert result.returncode != 0
        assert "differs from selected CustomOp cohort" in result.stderr
        return
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert "QueryTarget" in calls[0]["name"]
    assert len(calls) == (2 if native_linux else 4)
    if native_linux:
        assert calls[1]["name"] == "QnnHTPUdoAotTests.UDO_AOT_LoadContext"
    else:
        assert [call["name"] for call in calls[1:]] == [
            "*UDO_Op_MyAdd*",
            "QnnHTPUdoTests.UDO_AOT_GenerateContext",
            "QnnHTPUdoTests.UDO_AOT_LoadContext",
        ]
        assert not (package / "contexts").exists()
    assert all(call["target"] == f"{arch}:{soc}:8" for call in calls[2:])


def test_linux_runner_generates_and_reloads_contexts_during_testing(producer, monkeypatch):
    build, sdk = producer
    prepare(build, TARGETS, sdk)
    runner = build / "onnxruntime_provider_test"
    runner.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\nfrom pathlib import Path\n"
        "name = next(arg.split('=', 1)[1] for arg in sys.argv if arg.startswith('--gtest_filter='))\n"
        "report = next(arg.split('xml:', 1)[1] for arg in sys.argv if arg.startswith('--gtest_output='))\n"
        "directory = Path(os.environ.get('ORT_QNN_UDO_CONTEXT_DIR', '.'))\n"
        "if 'GenerateContext' in name: (directory / 'myadd_ctx.onnx').write_text('context')\n"
        "if 'LoadContext' in name: assert (directory / 'myadd_ctx.onnx').is_file()\n"
        "with Path('calls.jsonl').open('a') as stream:\n"
        "    stream.write(json.dumps({'name': name, 'pid': os.getpid(), 'domain': os.environ.get('ORT_QNN_CUSTOM_OP_DOMAINS')}) + '\\n')\n"
        'Path(report).write_text(\'<testsuites tests="1"><testcase name="pass"/></testsuites>\')\n'
    )
    runner.chmod(0o755)
    monkeypatch.setenv("ORT_QNN_CUSTOM_OP_DOMAINS", "caller:OtherOp")
    script = build / "custom_op/run_custom_op_tests.sh"
    result = subprocess.run(["sh", str(script)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in (build / "calls.jsonl").read_text().splitlines()]
    assert calls[0]["name"] == "*UDO_Op_MyAdd*"
    assert len(calls) == 1 + 2 * len(json.loads(TARGETS.read_text()))
    for i in range(1, len(calls), 2):
        assert "GenerateContext" in calls[i]["name"]
        assert "LoadContext" in calls[i + 1]["name"]
        assert calls[i]["pid"] != calls[i + 1]["pid"]
    assert all(call["domain"] is None for call in calls)
    assert not (build / "custom_op/contexts").exists()
    assert (build / "custom_op_contexts/81/target.txt").read_text().strip() == "81:87:8"
