# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

TARGETS = Path(__file__).parents[1] / "custom_op_targets.json"


@pytest.mark.parametrize("report", ["<testcase><skipped/></testcase>", '<testsuites tests="0"/>'])
def test_packaged_runner_rejects_skips_and_empty_suites(tmp_path, report):
    package = tmp_path / "custom_op"
    package.mkdir()
    (package / "targets").mkdir()
    (package / "targets/73.txt").write_text("73:60:8")
    script = package / "run_custom_op_tests.sh"
    shutil.copyfile(TARGETS.parent / "run_custom_op_tests.sh", script)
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
    shutil.copyfile(TARGETS.parent / "run_custom_op_tests.sh", script)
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


@pytest.mark.parametrize("windows_profile", [False, True])
def test_linux_runner_generates_and_reloads_contexts_during_testing(tmp_path, monkeypatch, windows_profile):
    build = tmp_path
    package = build / "custom_op"
    (package / "targets").mkdir(parents=True)
    (package / "sdk-identity.json").write_text("{}")
    native = json.loads(TARGETS.read_text())
    for arch, target in native.items():
        (package / f"targets/{arch}.txt").write_text(
            ":".join(str(target[key]) for key in ("htp_arch", "soc_model", "vtcm_mb"))
        )
    original_metadata = {p.name: p.read_bytes() for p in (package / "targets").glob("*.txt")}
    targets = TARGETS.with_name("custom_op_windows_targets.json") if windows_profile else TARGETS
    selected = json.loads(targets.read_text())
    if windows_profile:
        (package / "windows/targets").mkdir(parents=True)
        for arch, target in selected.items():
            (package / f"windows/targets/{arch}.txt").write_text(
                ":".join(str(target[key]) for key in ("htp_arch", "soc_model", "vtcm_mb"))
            )
    shutil.copyfile(TARGETS.parent / "run_custom_op_tests.sh", package / "run_custom_op_tests.sh")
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
    if windows_profile:
        monkeypatch.setenv("ORT_QNN_UDO_TARGETS_DIR", str(package / "windows/targets"))
    script = build / "custom_op/run_custom_op_tests.sh"
    result = subprocess.run(["sh", str(script)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in (build / "calls.jsonl").read_text().splitlines()]
    assert calls[0]["name"] == "*UDO_Op_MyAdd*"
    assert len(calls) == 1 + 2 * len(json.loads(targets.read_text()))
    for i in range(1, len(calls), 2):
        assert "GenerateContext" in calls[i]["name"]
        assert "LoadContext" in calls[i + 1]["name"]
        assert calls[i]["pid"] != calls[i + 1]["pid"]
    assert all(call["domain"] is None for call in calls)
    assert not (build / "custom_op/contexts").exists()
    assert {p.name: p.read_bytes() for p in (package / "targets").glob("*.txt")} == original_metadata
    assert {p.name for p in (build / "custom_op_contexts").iterdir() if p.is_dir()} == set(selected)
    for arch, target in selected.items():
        assert (build / f"custom_op_contexts/{arch}/target.txt").read_text().strip() == ":".join(
            str(target[key]) for key in ("htp_arch", "soc_model", "vtcm_mb")
        )


@pytest.mark.parametrize(
    "android,failure",
    [(False, None), (False, "GenerateContext"), (False, "LoadContext"), (False, "publish"), (True, None)],
)
def test_context_rerun_publishes_only_validated_outputs(tmp_path, monkeypatch, android, failure):
    package = tmp_path / "custom_op"
    (package / "targets").mkdir(parents=True)
    (package / "sdk-identity.json").write_text('{"sdk": "B"}')
    for arch, target in json.loads(TARGETS.read_text()).items():
        (package / f"targets/{arch}.txt").write_text(
            ":".join(str(target[key]) for key in ("htp_arch", "soc_model", "vtcm_mb"))
        )
    script = package / "run_custom_op_tests.sh"
    shutil.copyfile(TARGETS.parent / "run_custom_op_tests.sh", script)
    # Reuse SDK A outputs, including files that a new invocation must not retain.
    context_root = tmp_path / "published outputs"
    for arch in json.loads(TARGETS.read_text()):
        context = context_root / arch
        context.mkdir(parents=True)
        (context / "myadd_ctx.onnx").write_text("SDK A model")
        (context / "old.bin").write_text("SDK A binary")
        (context / "target.txt").write_text((package / f"targets/{arch}.txt").read_text())
    (context_root / "sdk-identity.json").write_text('{"sdk": "A"}')

    def snapshot():
        return {
            str(path.relative_to(context_root)): path.read_bytes() for path in context_root.rglob("*") if path.is_file()
        }

    previous = snapshot()
    monkeypatch.setenv("ORT_QNN_UDO_CONTEXT_DIR", str(context_root) + "/")
    monkeypatch.delenv("ORT_QNN_UDO_REQUIRED_HTP_ARCH", raising=False)
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "uname").write_text(
        '#!/bin/sh\nif [ "$1" = "-s" ]; then echo Linux; else echo ' + ("aarch64" if android else "x86_64") + "; fi\n"
    )
    (tools / "getprop").write_text("#!/bin/sh\necho 35\n")
    if failure == "publish":
        real_mv = shutil.which("mv")
        (tools / "mv").write_text(f'#!/bin/sh\ncase "$2" in */outputs) exit 23;; esac\nexec "{real_mv}" "$@"\n')
    for tool in tools.iterdir():
        tool.chmod(0o755)
    monkeypatch.setenv("PATH", str(tools) + os.pathsep + os.environ["PATH"])
    runner = tmp_path / "onnxruntime_provider_test"
    runner.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\nfrom pathlib import Path\n"
        "name = next(arg.split('=', 1)[1] for arg in sys.argv if arg.startswith('--gtest_filter='))\n"
        "report = next(arg.split('xml:', 1)[1] for arg in sys.argv if arg.startswith('--gtest_output='))\n"
        "directory = Path(os.environ['ORT_QNN_UDO_CONTEXT_DIR'])\n"
        "if 'QueryTarget' in name: (directory / 'custom_op_device_target.txt').write_text('81:87:8')\n"
        "if 'GenerateContext' in name:\n"
        "    assert not list(directory.iterdir()), 'Generation must start in an empty directory'\n"
        "    (directory / 'myadd_ctx.onnx').write_text('SDK B model')\n"
        "    (directory / 'new.bin').write_text('SDK B binary')\n"
        "if 'LoadContext' in name:\n"
        "    assert (directory / 'myadd_ctx.onnx').read_text() == 'SDK B model'\n"
        "    assert (directory / 'new.bin').read_text() == 'SDK B binary'\n"
        f"if {failure!r} and {failure!r} in name and os.environ['ORT_QNN_UDO_CONTEXT_TARGET'].startswith('75:'):\n"
        "    sys.exit(23)\n"
        'Path(report).write_text(\'<testsuites tests="1"><testcase name="pass"/></testsuites>\')\n'
    )
    runner.chmod(0o755)
    result = subprocess.run(["sh", str(script)], capture_output=True, text=True, check=False)
    if failure:
        assert result.returncode == 23, result.stderr
        assert snapshot() == previous
    else:
        assert result.returncode == 0, result.stderr
        assert (context_root / "sdk-identity.json").read_bytes() == (package / "sdk-identity.json").read_bytes()
        expected = {"81"} if android else set(json.loads(TARGETS.read_text()))
        assert {path.name for path in context_root.iterdir() if path.is_dir()} == expected
        for arch in expected:
            assert {path.name for path in (context_root / arch).iterdir()} == {
                "myadd_ctx.onnx",
                "new.bin",
                "target.txt",
            }
            assert (context_root / arch / "myadd_ctx.onnx").read_text() == "SDK B model"
    assert not list(tmp_path.glob("published outputs.tmp.*"))


@pytest.mark.parametrize("kind", ["file", "relative-link", "absolute-link", "dangling-link"])
@pytest.mark.parametrize("suffix", ["", "/", "//"])
def test_producer_rejects_unsupported_root_without_mutation(tmp_path, kind, suffix):
    package = tmp_path / "custom_op"
    (package / "targets").mkdir(parents=True)
    (package / "targets/73.txt").write_text("73:60:8")
    script = package / "run_custom_op_tests.sh"
    shutil.copyfile(TARGETS.parent / "run_custom_op_tests.sh", script)
    runner = tmp_path / "onnxruntime_provider_test"
    runner.write_text("#!/bin/sh\nexit 99\n")
    runner.chmod(0o755)
    root = tmp_path / "published outputs"
    target = tmp_path / "previous contexts"
    target.mkdir()
    (target / "keep.bin").write_bytes(b"previous context")
    link_targets = {"relative-link": target.name, "absolute-link": str(target), "dangling-link": "missing"}
    if kind == "file":
        root.write_bytes(b"previous output file")
    else:
        root.symlink_to(link_targets[kind], target_is_directory=True)
    previous = root.lstat()
    env = os.environ | {"ORT_QNN_UDO_CONTEXT_DIR": str(root) + suffix}
    result = subprocess.run(["sh", str(script)], env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 1, result.stderr
    assert "context output root must be an actual directory" in result.stderr
    assert root.lstat() == previous
    if kind == "file":
        assert root.read_bytes() == b"previous output file"
    else:
        assert os.readlink(root) == link_targets[kind]
    assert (target / "keep.bin").read_bytes() == b"previous context"
    assert not list(tmp_path.glob("published outputs.tmp.*"))
    assert not list(tmp_path.glob("*.results.xml"))
