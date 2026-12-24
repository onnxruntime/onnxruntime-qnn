# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Exercise build.sh mode transitions without downloading SDKs or compiling ORT."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

QCOM_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(QCOM_ROOT))
sys.path.insert(0, str(QCOM_ROOT / "scripts/all"))

from build_and_test import TaskLibrary  # noqa: E402
from ep_build.plan import TASK_DEPENDENCIES, Plan  # noqa: E402
from qairt_sdk_identity import require_build_sdk, sdk_identity  # noqa: E402

SCRIPT = Path(__file__).resolve().parent.parent / "build.sh"
MODE_FLAGS = {
    "normal": [],
    "internal": ["--enable-qnn-internal-test-symbols"],
    "coverage": ["--enable-coverage"],
}


@pytest.fixture
def build_repo(tmp_path: Path) -> Path:
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True, capture_output=True)
    scripts = tmp_path / "qcom/scripts/linux"
    scripts.mkdir(parents=True)
    shutil.copy2(SCRIPT.parent / "common.sh", scripts / "common.sh")
    (scripts / "tools.sh").write_text(
        'get_tools_dir() { echo "${REPO_ROOT}/fake-tools"; }\n'
        "get_cmake_bindir() { get_tools_dir; }\n"
        "get_ninja_bindir() { get_tools_dir; }\n"
        "get_llvm_contentdir() { get_tools_dir; }\n"
        "get_hexagon_sdk_contentdir() { get_tools_dir; }\n"
        "get_java17_bindir() { get_tools_dir; }\n"
        "get_java17_contentdir() { get_tools_dir; }\n"
        "get_android_sdk_root() { get_tools_dir; }\n"
        "get_android_ndk_root() { get_tools_dir; }\n"
    )
    test_runner = scripts / "run_tests.sh"
    test_runner.write_text("#!/bin/sh\nexit 0\n")
    test_runner.chmod(0o755)
    all_scripts = tmp_path / "qcom/scripts/all"
    all_scripts.mkdir()
    shutil.copy2(QCOM_ROOT / "scripts/all/ort_build_identity.py", all_scripts / "ort_build_identity.py")
    (all_scripts / "python_test_files.txt").touch()
    (all_scripts / "fetch_cmake_deps.py").touch()
    shutil.copy2(QCOM_ROOT / "scripts/all/qairt_sdk_identity.py", all_scripts / "qairt_sdk_identity.py")
    sdk = tmp_path / "fake-qairt"
    sdk.mkdir()
    (sdk / "sdk.yaml").write_text("version: 2.52.0\nbuild_id: 261104115025\n")
    (all_scripts / "custom_op").mkdir()
    (all_scripts / "custom_op/prepare_custom_op.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        "name = 'custom-op-arm-prepare.txt' if '--producer-package' in sys.argv else 'custom-op-prepare.txt'\n"
        "Path(name).write_text(' '.join(sys.argv[1:]))\n"
    )
    (all_scripts / "archive_tests.py").write_text(
        """import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--config")
parser.add_argument("--target-platform")
parser.add_argument("--qairt-sdk-root")
args = parser.parse_args()
Path("archive-call.json").write_text(json.dumps(vars(args)))
"""
    )
    tools = tmp_path / "fake-tools"
    tools.mkdir()
    (tools / "ctest").touch()
    (tools / "python").symlink_to(sys.executable)
    builder = tmp_path / "tools/ci_build/build.py"
    builder.parent.mkdir(parents=True)
    builder.write_text(
        """import argparse
import json
import os
import shutil
import sys
from pathlib import Path

parser = argparse.ArgumentParser(allow_abbrev=False)
parser.add_argument("--build_dir", type=Path)
parser.add_argument("--config")
parser.add_argument("--update", action="store_true")
parser.add_argument("--build", action="store_true")
args, _ = parser.parse_known_args()
config_dir = args.build_dir / args.config
marker = args.build_dir / f"qnn-build-mode-{args.config}.txt"
with (args.build_dir / "calls.jsonl").open("a") as log:
    log.write(json.dumps({"update": args.update, "marker_exists": marker.exists()}) + "\\n")

# Model configure changing persistent settings before compilation can fail.
configured = config_dir / "configured-mode.json"
if args.update:
    definitions = dict(
        arg.split("=", 1)
        for arg in sys.argv[1:]
        if arg.startswith(("ENABLE_COVERAGE:BOOL=", "onnxruntime_QNN_ENABLE_INTERNAL_TEST_SYMBOLS:BOOL=", "onnxruntime_QNN_BUILD_UDO_OP_PACKAGES:BOOL="))
    )
    configured.write_text(json.dumps(definitions))
    (config_dir / "build.ninja").touch()
if os.environ["FAKE_BUILD_FAIL"] == "1":
    sys.exit(17)
if args.build:
    shutil.copyfile(configured, config_dir / "built-mode.json")
"""
    )
    return tmp_path


def run_build(
    repo: Path,
    mode: str,
    *,
    fail: bool = False,
    build_dir_suffix: str | None = None,
    task_mode: str = "build",
    target_arch: str = "x86_64",
    target_platform: str = "linux",
    udo_packages: str | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ | {
        "PATH": f"{repo / 'fake-tools'}{os.pathsep}{os.environ['PATH']}",
        "ORT_BUILD_PRUNE_PACKAGES": "0",
        "ORT_BUILD_XTRACE": "",
        "ORT_NIGHTLY_BUILD": "0",
        "ORT_VERSION_SUFFIX": "",
        "FAKE_BUILD_FAIL": "1" if fail else "0",
    }
    env.pop("ORT_QNN_BUILD_UDO_OP_PACKAGES", None)
    if udo_packages is not None:
        env["ORT_QNN_BUILD_UDO_OP_PACKAGES"] = udo_packages
    args = [
        "bash",
        str(SCRIPT),
        f"--target-platform={target_platform}",
        f"--target-arch={target_arch}",
        "--config=RelWithDebInfo",
        f"--mode={task_mode}",
        "--no-use-cache",
        f"--qairt-sdk-root={repo / 'fake-qairt'}",
        *MODE_FLAGS[mode],
    ]
    if build_dir_suffix is not None:
        args.append(f"--build-dir-suffix={build_dir_suffix}")

    return subprocess.run(
        args,
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def assert_built_mode(repo: Path, mode: str) -> None:
    root = repo / "build/linux-x86_64"
    coverage = "ON" if mode == "coverage" else "OFF"
    symbols = "OFF" if mode == "normal" else "ON"
    expected = {
        "ENABLE_COVERAGE:BOOL": coverage,
        "onnxruntime_QNN_ENABLE_INTERNAL_TEST_SYMBOLS:BOOL": symbols,
        "onnxruntime_QNN_BUILD_UDO_OP_PACKAGES:BOOL": "ON",
    }
    for name in ("configured-mode.json", "built-mode.json"):
        assert json.loads((root / "RelWithDebInfo" / name).read_text()) == expected
    assert (root / "qnn-build-mode-RelWithDebInfo.txt").read_text().strip() == (
        f"coverage={coverage};internal_symbols={symbols};udo=ON"
    )


@pytest.mark.parametrize("mode", MODE_FLAGS)
def test_successful_build_reuses_unchanged_mode(build_repo: Path, mode: str) -> None:
    for _ in range(2):
        result = run_build(build_repo, mode)
        assert result.returncode == 0, result.stderr
        assert_built_mode(build_repo, mode)

    calls = (build_repo / "build/linux-x86_64/calls.jsonl").read_text().splitlines()
    assert [json.loads(call) for call in calls] == [
        {"update": True, "marker_exists": False},
        {"update": False, "marker_exists": True},
    ]


def test_successful_mode_switches_reconfigure_and_replace_marker(build_repo: Path) -> None:
    cached_output = build_repo / "build/linux-x86_64/RelWithDebInfo/cached-object.o"
    for index, mode in enumerate(("normal", "coverage", "internal", "normal")):
        result = run_build(build_repo, mode)
        assert result.returncode == 0, result.stderr
        assert_built_mode(build_repo, mode)
        if index:
            assert cached_output.read_text() == "preserve incremental outputs"
        else:
            cached_output.write_text("preserve incremental outputs")

    calls = (build_repo / "build/linux-x86_64/calls.jsonl").read_text().splitlines()
    assert len(calls) == 4
    assert all(json.loads(call) == {"update": True, "marker_exists": False} for call in calls)


@pytest.mark.parametrize("target_arch", ["x86_64", "x86_64_ubuntu_22_04", "aarch64_manylinux_2_34"])
def test_source_test_mode_does_not_reconfigure_container_build(build_repo: Path, target_arch: str) -> None:
    result = run_build(build_repo, "normal", target_arch=target_arch)
    assert result.returncode == 0, result.stderr
    root = build_repo / f"build/linux-{target_arch}"
    cache = root / "RelWithDebInfo/CMakeCache.txt"
    container_cache = (
        f"CMAKE_CACHEFILE_DIR:INTERNAL=/ort/build/linux-{target_arch}/RelWithDebInfo\n"
        "CMAKE_HOME_DIRECTORY:INTERNAL=/ort/cmake\n"
    )
    cache.write_text(container_cache)
    # The container writes different SDK paths and may not export host-side markers.
    (root / "qairt-sdk-path-RelWithDebInfo.txt").write_text("/ort_caches/qairt")
    (root / "ort-build-identity-RelWithDebInfo.txt").unlink()
    result = run_build(build_repo, "normal", task_mode="test", target_arch=target_arch)
    assert result.returncode == 0, result.stderr
    calls = (root / "calls.jsonl").read_text().splitlines()
    assert len(calls) == 1
    assert cache.read_text() == container_cache


@pytest.mark.parametrize("initial_mode", ["normal", "coverage"])
@pytest.mark.parametrize("retry_original_mode", [False, True], ids=["retry-new-mode", "restore-original-mode"])
def test_failed_switch_forces_reconfigure_on_retry(
    build_repo: Path, initial_mode: str, retry_original_mode: bool
) -> None:
    result = run_build(build_repo, initial_mode)
    assert result.returncode == 0, result.stderr

    result = run_build(build_repo, "internal", fail=True)
    assert result.returncode == 17, result.stderr
    root = build_repo / "build/linux-x86_64"
    marker_after_failure = (root / "qnn-build-mode-RelWithDebInfo.txt").exists()
    assert json.loads((root / "RelWithDebInfo/configured-mode.json").read_text()) == {
        "ENABLE_COVERAGE:BOOL": "OFF",
        "onnxruntime_QNN_ENABLE_INTERNAL_TEST_SYMBOLS:BOOL": "ON",
        "onnxruntime_QNN_BUILD_UDO_OP_PACKAGES:BOOL": "ON",
    }

    retry_mode = initial_mode if retry_original_mode else "internal"
    result = run_build(build_repo, retry_mode)
    assert result.returncode == 0, result.stderr
    assert_built_mode(build_repo, retry_mode)
    assert not marker_after_failure
    calls = (root / "calls.jsonl").read_text().splitlines()
    assert len(calls) == 3
    assert all(json.loads(call) == {"update": True, "marker_exists": False} for call in calls)


def test_internal_symbol_public_task_passes_required_build_flags(tmp_path: Path) -> None:
    task_library = TaskLibrary(
        python_executable=Path(sys.executable),
        venv_path=tmp_path / "venv",
        config="Release",
        target_py_version=None,
        ort_prebuilt_root=None,
        qairt_sdk_root=None,
        docker_ccache_root=None,
        build_nuget=False,
        build_archive=False,
        build_aar=False,
    )
    plan = Plan()
    task_library.build_ort_linux_x86_64_internal_symbols(plan)

    planned_tasks = []
    plan.for_each(lambda step_id, task: planned_tasks.append((step_id, task)))
    assert len(planned_tasks) == 1
    step_id, task = planned_tasks[0]
    assert step_id == "build_ort_linux_x86_64_internal_symbols"
    command = task.executables_and_args[0]
    assert "--enable-qnn-internal-test-symbols" in command
    assert "--build-dir-suffix=internal-symbols" in command


def test_internal_symbol_test_task_uses_isolated_build_directory(tmp_path: Path) -> None:
    task_library = TaskLibrary(
        python_executable=Path(sys.executable),
        venv_path=tmp_path / "venv",
        config="Release",
        target_py_version=None,
        ort_prebuilt_root=None,
        qairt_sdk_root=None,
        docker_ccache_root=None,
        build_nuget=False,
        build_archive=False,
        build_aar=False,
    )
    plan = Plan()
    task_library.test_ort_linux_x86_64_internal_symbols(plan)

    planned_tasks = []
    plan.for_each(lambda step_id, task: planned_tasks.append((step_id, task)))
    assert len(planned_tasks) == 1
    step_id, task = planned_tasks[0]
    assert step_id == "test_ort_linux_x86_64_internal_symbols"
    command = task.executables_and_args[0]
    assert "--mode=test" in command
    assert "--enable-qnn-internal-test-symbols" in command
    assert "--build-dir-suffix=internal-symbols" in command


@pytest.mark.parametrize(
    ("task_name", "mode"),
    [
        ("_build_ort_linux_x86_64_ubuntu_22_04_internal_symbols", "build"),
        ("archive_ort_linux_x86_64_ubuntu_22_04_internal_symbols", "archive"),
        ("test_ort_linux_x86_64_ubuntu_22_04_internal_symbols", "test"),
    ],
)
def test_ubuntu_22_04_internal_symbol_tasks_use_isolated_build_directory(
    tmp_path: Path, task_name: str, mode: str
) -> None:
    task_library = TaskLibrary(
        python_executable=Path(sys.executable),
        venv_path=tmp_path / "venv",
        config="Release",
        target_py_version="3.12",
        ort_prebuilt_root=None,
        qairt_sdk_root=None,
        docker_ccache_root=None,
        build_nuget=False,
        build_archive=False,
        build_aar=False,
    )
    plan = Plan()
    getattr(task_library, task_name)(plan)

    planned_tasks = []
    plan.for_each(lambda step_id, task: planned_tasks.append((step_id, task)))
    assert len(planned_tasks) == 1
    command = planned_tasks[0][1].executables_and_args[0]
    assert f"--mode={mode}" in command
    assert "--target-arch=x86_64_ubuntu_22_04" in command
    assert "--enable-qnn-internal-test-symbols" in command
    assert "--build-dir-suffix=internal-symbols" in command


def test_build_dir_suffix_uses_isolated_directory(build_repo: Path) -> None:
    result = run_build(build_repo, "internal", build_dir_suffix="internal-symbols")
    assert result.returncode == 0, result.stderr

    root = build_repo / "build/linux-x86_64-internal-symbols"
    assert (root / "RelWithDebInfo/built-mode.json").is_file()
    assert not (build_repo / "build/linux-x86_64").exists()


def test_archive_uses_suffixed_target_platform(build_repo: Path) -> None:
    result = run_build(
        build_repo,
        "internal",
        build_dir_suffix="internal-symbols",
        task_mode="archive",
    )
    assert result.returncode == 0, result.stderr
    archive_call = json.loads((build_repo / "archive-call.json").read_text())
    assert archive_call["target_platform"] == "linux-x86_64-internal-symbols"


@pytest.mark.parametrize("suffix", ["../escape", "bad suffix", "/absolute"])
def test_build_dir_suffix_rejects_unsafe_values(build_repo: Path, suffix: str) -> None:
    result = run_build(build_repo, "internal", build_dir_suffix=suffix)
    assert result.returncode != 0
    assert f"Invalid --build-dir-suffix: {suffix}" in result.stderr
    assert not (build_repo / "build").exists()


@pytest.mark.parametrize(
    "target_arch,override,expected",
    [
        ("x86_64", None, "ON"),
        ("x86_64_ubuntu_22_04", None, "ON"),
        ("aarch64", None, "OFF"),
        ("x86_64_ubuntu_22_04", "OFF", "OFF"),
        ("x86_64_ubuntu_22_04", "ON", "ON"),
    ],
)
def test_custom_op_package_mode(build_repo: Path, target_arch: str, override: str | None, expected: str) -> None:
    result = run_build(build_repo, "normal", target_arch=target_arch, udo_packages=override)
    assert result.returncode == 0, result.stderr
    root = build_repo / f"build/linux-{target_arch}"
    definitions = json.loads((root / "RelWithDebInfo/built-mode.json").read_text())
    assert definitions["onnxruntime_QNN_BUILD_UDO_OP_PACKAGES:BOOL"] == expected
    assert (root / "qnn-build-mode-RelWithDebInfo.txt").read_text().strip().endswith(f";udo={expected}")


def test_ubuntu_custom_op_opt_in_reconfigures(build_repo: Path) -> None:
    for override in ("OFF", None):
        result = run_build(build_repo, "normal", target_arch="x86_64_ubuntu_22_04", udo_packages=override)
        assert result.returncode == 0, result.stderr
    root = build_repo / "build/linux-x86_64_ubuntu_22_04"
    calls = [json.loads(line) for line in (root / "calls.jsonl").read_text().splitlines()]
    assert all(call["update"] for call in calls)
    definitions = json.loads((root / "RelWithDebInfo/built-mode.json").read_text())
    assert definitions["onnxruntime_QNN_BUILD_UDO_OP_PACKAGES:BOOL"] == "ON"


@pytest.mark.parametrize("optout", [False, True])
def test_linux_arm_archive_stages_without_host_generation(build_repo, optout):
    result = run_build(build_repo, "normal", target_arch="aarch64", udo_packages="OFF" if optout else "ON")
    assert result.returncode == 0, result.stderr
    result = run_build(
        build_repo, "normal", target_arch="aarch64", task_mode="archive", udo_packages="OFF" if optout else "ON"
    )
    assert result.returncode == 0, result.stderr
    assert not (build_repo / "custom-op-prepare.txt").exists()
    assert (build_repo / "custom-op-arm-prepare.txt").exists() != optout
    if not optout:
        preparation = (build_repo / "custom-op-arm-prepare.txt").read_text()
        assert str(build_repo / "build/custom-op-packages/RelWithDebInfo/custom_op") in preparation


@pytest.mark.parametrize("optout", [False, True])
def test_android_archive_does_not_require_linux_producer(build_repo, optout):
    result = run_build(
        build_repo,
        "normal",
        target_platform="android",
        target_arch="aarch64",
        task_mode="archive",
        udo_packages="OFF" if optout else "ON",
    )
    assert result.returncode == 0, result.stderr
    assert not (build_repo / "build/linux-x86_64").exists()
    preparation = build_repo / "custom-op-prepare.txt"
    assert preparation.exists() != optout
    if not optout:
        assert "--build" in preparation.read_text()
        assert "--host-build" not in preparation.read_text()
    archive = json.loads((build_repo / "archive-call.json").read_text())
    assert archive["target_platform"] == "android-aarch64"


@pytest.mark.parametrize("mode", ["normal", "internal"])
@pytest.mark.parametrize("arch", ["x86_64_ubuntu_22_04", "aarch64_manylinux_2_34"])
def test_build_records_sdk_identity_independent_of_container_stamp(build_repo, mode, arch):
    result = run_build(build_repo, mode, target_arch=arch)
    assert result.returncode == 0, result.stderr
    build = build_repo / f"build/linux-{arch}/RelWithDebInfo"
    (build.parent / "qairt-sdk-path-RelWithDebInfo.txt").write_text("/ort_caches/qairt")
    sdk = build_repo / "fake-qairt"
    assert require_build_sdk(build, sdk) == sdk_identity(sdk)


def test_failed_build_does_not_publish_sdk_identity(build_repo):
    result = run_build(build_repo, "normal", fail=True)
    assert result.returncode != 0
    assert not (build_repo / "build/linux-x86_64/qairt-sdk-identity-RelWithDebInfo.json").exists()


@pytest.mark.parametrize("change", ["manifest", "missing-stamp", "corrupt-stamp"])
def test_sdk_identity_change_replaces_cached_outputs(build_repo, change):
    assert run_build(build_repo, "normal").returncode == 0
    build = build_repo / "build/linux-x86_64/RelWithDebInfo"
    stale_runtime = build / "libQnnHtp.so"
    stale_runtime.write_text("previous SDK runtime")
    stamp = build.parent / "qairt-sdk-identity-RelWithDebInfo.json"
    sdk = build_repo / "fake-qairt"
    if change == "manifest":
        (sdk / "sdk.yaml").write_text("version: 2.53.0\nbuild_id: replacement\n")
    elif change == "missing-stamp":
        stamp.unlink()
    else:
        stamp.write_text("invalid json")
    result = run_build(build_repo, "normal")
    assert result.returncode == 0, result.stderr
    assert not stale_runtime.exists()
    calls = [json.loads(line) for line in (build.parent / "calls.jsonl").read_text().splitlines()]
    assert calls[-1]["update"]
    assert require_build_sdk(build, sdk) == sdk_identity(sdk)


def test_failed_sdk_replacement_does_not_certify_old_outputs(build_repo):
    assert run_build(build_repo, "normal").returncode == 0
    build = build_repo / "build/linux-x86_64/RelWithDebInfo"
    (build / "libQnnHtp.so").write_text("previous SDK runtime")
    (build_repo / "fake-qairt/sdk.yaml").write_text("version: 2.53.0\nbuild_id: replacement\n")
    assert run_build(build_repo, "normal", fail=True).returncode == 17
    assert not (build / "libQnnHtp.so").exists()
    assert not (build.parent / "qairt-sdk-identity-RelWithDebInfo.json").exists()
    assert run_build(build_repo, "normal").returncode == 0
    require_build_sdk(build, build_repo / "fake-qairt")


@pytest.mark.parametrize(
    "name",
    [
        "archive_ort_linux_aarch64_manylinux_2_34",
        "archive_ort_linux_aarch64_manylinux_2_34_internal_symbols",
        "archive_ort_linux_aarch64_oe_gcc11_2",
    ],
)
def test_arm64_archives_depend_on_built_dsp_packages(name):
    assert "build_custom_op_packages" in TASK_DEPENDENCIES[name]
    assert "archive_ort_linux_x86_64" not in TASK_DEPENDENCIES[name]


@pytest.mark.parametrize(
    "packages,external,expected", [("ON", "", True), ("OFF", "", False), ("ON", "/producer", False)]
)
def test_arm64_package_dependency_respects_fixture_selection(packages, external, expected):
    env = os.environ | {"ORT_QNN_BUILD_UDO_OP_PACKAGES": packages, "ORT_QNN_UDO_HOST_BUILD": external}
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json,sys; sys.path.insert(0,sys.argv[1]); import build_and_test; "
            "from ep_build.plan import TASK_DEPENDENCIES; "
            "print(json.dumps({k:v for k,v in TASK_DEPENDENCIES.items() if k.startswith('archive_ort_linux_aarch64')}))",
            str(QCOM_ROOT),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    dependencies = json.loads(result.stdout)
    assert len(dependencies) == 3
    assert all(("build_custom_op_packages" in deps) == expected for deps in dependencies.values())
    assert all("archive_ort_linux_x86_64" not in deps for deps in dependencies.values())


@pytest.fixture
def ordinary_runner(build_repo):
    build = build_repo / "build/Release"
    build.mkdir(parents=True)
    shutil.copy2(SCRIPT.parent / "run_tests.sh", build / "run_tests.sh")
    (build / "onnxruntime_plugin_ep_onnx_test").write_text("#!/bin/sh\nexit 0\n")
    (build / "onnxruntime_plugin_ep_onnx_test").chmod(0o755)
    with (build_repo / "qcom/scripts/linux/tools.sh").open("a") as stream:
        stream.write('get_onnx_models_dir() { echo "${REPO_ROOT}/models"; }\n')
    (build_repo / "models/testdata/qdq-with-context-cache").mkdir(parents=True)
    scripts = build_repo / "qcom/scripts/all"
    (scripts / "model_test_filter.py").write_text(
        "import sys\nfrom pathlib import Path\nPath(sys.argv[sys.argv.index('--destination')+1]).mkdir()\n"
    )
    (scripts / "model_test_log_to_junit_xml.py").write_text("print('<testsuite/>')\n")

    def run(arch, accuracy=None, *, required=""):
        tools = build_repo / "fake-tools"
        (tools / "uname").write_text(f"#!/bin/sh\necho {arch}\n")
        (tools / "uname").chmod(0o755)
        env = os.environ | {
            "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}",
            "ORT_QNN_UDO_REQUIRED_HTP_ARCH": required,
            "QNN_UT_TWO_PASS_SNAPSHOT_ACCURACY": "",
            "ORT_BUILD_XTRACE": "",
        }
        env.pop("QNN_UT_RUN_ACCURACY", None)
        if accuracy is not None:
            env["QNN_UT_RUN_ACCURACY"] = accuracy
        return subprocess.run(
            ["bash", str(build / "run_tests.sh")],
            cwd=build_repo,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    return build, run


@pytest.mark.parametrize(
    "arch,required,policy,fixture,executes",
    [
        ("aarch64", "", "ON", True, False),
        ("aarch64", "73", "ON", True, True),
        ("aarch64", "73", "OFF", False, True),
        ("x86_64", "", "ON", True, True),
        ("x86_64", "", "OFF", True, False),
        ("x86_64", "", "OFF", False, False),
    ],
)
def test_ordinary_runner_requires_arm64_cohort(ordinary_runner, arch, required, policy, fixture, executes):
    build, run = ordinary_runner
    (build / "custom_op_policy.txt").write_text(policy + "\n")
    (build / "CTestTestfile.cmake").write_text(
        "# Build directory: /previous/build\nadd_test(onnxruntime_provider_test --gtest_filter=-QnnAcc_*)\n"
    )
    (build / "ctest").write_text("#!/bin/sh\nexit 0\n")
    (build / "ctest").chmod(0o755)
    if fixture:
        (build / "custom_op").mkdir()
        (build / "custom_op/run_custom_op_tests.sh").write_text("#!/bin/sh\nexit 23\n")
    result = run(arch, required=required)
    # The mocked CustomOp test fails; ordinary ctest/model runners pass. This
    # checks both activation and failure propagation, including missing fixtures.
    assert result.returncode == int(executes), result.stdout + result.stderr


@pytest.mark.parametrize("disabled_value", ["0", None], ids=["explicit-off", "unset"])
def test_x86_accuracy_filter_follows_each_test_run(ordinary_runner, disabled_value):
    ctest = shutil.which("ctest")
    if ctest is None:
        pytest.skip("CTest is required to verify the provider test arguments")
    build, run = ordinary_runner
    (build / "ctest").symlink_to(ctest)
    provider = build / "onnxruntime_provider_test"
    provider.write_text('#!/bin/sh\nprintf "%s\\n" "$1" > provider-filter.txt\n')
    provider.chmod(0o755)
    testfile = build / "CTestTestfile.cmake"
    other_test = 'add_test([=[onnxruntime_provider_test_other]=] "/bin/true" "--gtest_filter=*")'
    testfile.write_text(
        "# Build directory: /previous/build\n"
        'add_test([=[onnxruntime_provider_test]=] "/previous/build/onnxruntime_provider_test" "--gtest_filter=-QnnAcc_*")\n'
        + other_test
        + "\n"
    )

    for accuracy, expected in [("1", "*"), (disabled_value, "-QnnAcc_*"), ("1", "*")]:
        result = run("x86_64", accuracy)
        assert result.returncode == 0, result.stdout + result.stderr
        assert (build / "provider-filter.txt").read_text().strip() == f"--gtest_filter={expected}"
        assert other_test in testfile.read_text()


@pytest.mark.parametrize("packages", ["ON", "OFF", "missing-library"])
def test_fresh_x86_build_schedules_custom_op_aot_without_archiving(build_repo, monkeypatch, packages):
    """Use real preparation and test runners; mock only compilation and executables."""
    enabled = packages != "OFF"
    override = "ON" if enabled else "OFF"
    assert run_build(build_repo, "normal", udo_packages=override).returncode == 0
    build = build_repo / "build/linux-x86_64/RelWithDebInfo"
    assert not (build / "custom_op/run_custom_op_tests.sh").exists()
    assert not (build_repo / "archive-call.json").exists()
    all_scripts = build_repo / "qcom/scripts/all"
    shutil.rmtree(all_scripts / "custom_op")
    shutil.copytree(QCOM_ROOT / "scripts/all/custom_op", all_scripts / "custom_op")
    if enabled:
        htp = build / "custom_op/op_packages/htp"
        for directory in (htp, *(htp / f"hexagon-v{arch}" for arch in (73, 75, 79, 81))):
            directory.mkdir(parents=True)
            (directory / "libQnnMyAddOpPackage.so").write_text("compiled fixture")
        if packages == "missing-library":
            (htp / "hexagon-v81/libQnnMyAddOpPackage.so").unlink()
    shutil.copy2(SCRIPT.parent / "run_tests.sh", build_repo / "qcom/scripts/linux/run_tests.sh")
    # Let the test stage replace the initial fixture's non-executable placeholders.
    for name in ("run_tests.sh", "ctest"):
        (build / name).unlink()
    (build / "CTestTestfile.cmake").write_text("# Build directory: /previous/build\n")
    for executable in (build_repo / "fake-tools/ctest", build / "onnxruntime_plugin_ep_onnx_test"):
        executable.write_text("#!/bin/sh\nexit 0\n")
        executable.chmod(0o755)
    with (build_repo / "qcom/scripts/linux/tools.sh").open("a") as stream:
        stream.write('get_onnx_models_dir() { echo "${REPO_ROOT}/models"; }\n')
    (build_repo / "models/testdata/qdq-with-context-cache").mkdir(parents=True)
    (all_scripts / "model_test_filter.py").write_text(
        "import sys\nfrom pathlib import Path\nPath(sys.argv[sys.argv.index('--destination')+1]).mkdir()\n"
    )
    (all_scripts / "model_test_log_to_junit_xml.py").write_text("print('<testsuite/>')\n")
    provider = build / "onnxruntime_provider_test"
    provider.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\nfrom pathlib import Path\n"
        "name = next(arg.split('=', 1)[1] for arg in sys.argv if arg.startswith('--gtest_filter='))\n"
        "report = next(arg.split('xml:', 1)[1] for arg in sys.argv if arg.startswith('--gtest_output='))\n"
        "with Path('custom-op-calls.jsonl').open('a') as stream:\n"
        "    stream.write(json.dumps(name) + '\\n')\n"
        "if 'GenerateContext' in name:\n"
        "    context = Path(os.environ['ORT_QNN_UDO_CONTEXT_DIR'])\n"
        "    (context / 'myadd_ctx.onnx').write_text('generated model')\n"
        "    (context / 'myadd.bin').write_text('generated context')\n"
        'Path(report).write_text(\'<testsuites tests="1"><testcase name="executed"/></testsuites>\')\n'
    )
    provider.chmod(0o755)
    monkeypatch.setenv("ORT_QNN_UDO_CONTEXT_DIR", str(build / "custom_op_contexts"))
    monkeypatch.setenv("QNN_UT_TWO_PASS_SNAPSHOT_ACCURACY", "")
    result = run_build(build_repo, "normal", task_mode="test", udo_packages=override)
    if packages == "missing-library":
        assert result.returncode != 0
        assert "Missing or empty Custom Op artifact" in result.stderr
        assert not (build / "custom-op-calls.jsonl").exists()
        return
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (build_repo / "archive-call.json").exists()
    calls = build / "custom-op-calls.jsonl"
    if not enabled:
        assert not calls.exists()
        assert not (build / "custom_op/run_custom_op_tests.sh").exists()
        return
    executed = [json.loads(line) for line in calls.read_text().splitlines()]
    assert executed == ["*UDO_Op_MyAdd*"] + [
        name
        for _ in range(4)
        for name in ("QnnHTPUdoTests.UDO_AOT_GenerateContext", "QnnHTPUdoTests.UDO_AOT_LoadContext")
    ]
    assert not (build / "custom_op/contexts").exists()
    assert (build / "custom_op_contexts/81/myadd_ctx.onnx").is_file()


def test_native_archive_packages_windows_metadata_without_generating_contexts(build_repo):
    result = run_build(build_repo, "normal")
    assert result.returncode == 0, result.stderr
    result = run_build(build_repo, "normal", task_mode="archive")
    assert result.returncode == 0, result.stderr
    call = (build_repo / "custom-op-prepare.txt").read_text()
    assert "--profile windows" in call
    assert "custom_op_windows_targets.json" in call
    assert "--host-build" not in call
