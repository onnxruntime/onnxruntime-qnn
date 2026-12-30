# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import importlib
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest
from archive_testdata import _HANDLES
from archive_tests import archive_linux
from extract_testdata import MAPPING, extract


def _make_archive(path: Path, files: dict[str, str]) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        for arcname, content in files.items():
            zf.writestr(arcname, content)


@pytest.mark.parametrize(
    "target", ["linux-x86_64_ubuntu_22_04-internal-symbols", "linux-aarch64_manylinux_2_34-internal-symbols"]
)
@pytest.mark.parametrize("config", ["Release", "Debug", "RelWithDebInfo"])
def test_source_handoff_keeps_legacy_testdata_compatible(tmp_path, monkeypatch, target, config):
    monkeypatch.delenv("ORT_PREBUILT_ROOT", raising=False)
    monkeypatch.delenv("ORT_TEST_ASSETS_ROOT", raising=False)
    producer = tmp_path / "producer"
    source = producer / "build" / target / config / "_deps/ort_core-src/VERSION_NUMBER"
    source.parent.mkdir(parents=True)
    source.write_text("1.30.0\n")
    archive_linux(target, config, repo_root=producer)
    prefix = "" if config == "Release" else f"{config}-"
    consumer = tmp_path / "consumer"
    consumer.mkdir()
    with tarfile.open(producer / "build" / f"onnxruntime-tests-{prefix}{target}.tar.bz2") as archive:
        archive.extractall(consumer, filter="data")
    testdata = tmp_path / "testdata.zip"
    _make_archive(testdata, {"testdata/model.onnx": "source test model"})
    extract(testdata, target, repo_root=consumer, build_config=config)
    build = consumer / "build" / target / config
    assert (build / "testdata/model.onnx").read_text() == "source test model"
    assert (build / "ort-source-version.txt").read_text() == "1.30.0"
    assert not (build / "ort-runtime-version.txt").exists()


def test_mapping_contains_all_four_handles():
    assert set(MAPPING.keys()) == {"testdata", "pytorch-converted", "pytorch-operator", "node"}


def test_handles_match_extract_mapping():
    """Contract: archive_testdata._HANDLES and extract_testdata.MAPPING must declare the same handle set.

    qdc_runner.py also imports MAPPING; a key drift between producer (archive_testdata) and
    consumers (extract_testdata, qdc_runner) silently breaks testdata layout on at least one platform.
    """
    assert set(_HANDLES.keys()) == set(MAPPING.keys())


def test_extract_places_files_at_expected_paths(tmp_path):
    archive = tmp_path / "td.zip"
    _make_archive(
        archive,
        {
            "testdata/a.onnx": "A",
            "pytorch-converted/b.pb": "B",
            "pytorch-operator/c.pb": "C",
            "node/d.pb": "D",
        },
    )
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    extract(archive=archive, target_platform="linux-x86_64", repo_root=repo_root)
    assert (repo_root / "build/linux-x86_64/Release/testdata/a.onnx").read_text() == "A"
    assert (
        repo_root / "build/linux-x86_64/Release/_deps/onnx-src/onnx/backend/test/data/pytorch-converted/b.pb"
    ).read_text() == "B"
    assert (
        repo_root / "build/linux-x86_64/Release/_deps/onnx-src/onnx/backend/test/data/pytorch-operator/c.pb"
    ).read_text() == "C"
    assert (repo_root / "cmake/external/onnx/onnx/backend/test/data/node/d.pb").read_text() == "D"


def test_extract_rejects_unknown_handle(tmp_path):
    archive = tmp_path / "td.zip"
    _make_archive(archive, {"unexpected/a.onnx": "A"})
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    with pytest.raises(ValueError, match="unexpected"):
        extract(archive=archive, target_platform="linux-x86_64", repo_root=repo_root)


def test_extract_rejects_pinned_source_archive_for_prebuilt_tests(tmp_path, monkeypatch):
    sdk = tmp_path / "sdk"
    assets = tmp_path / "assets"
    for root in (sdk, assets):
        root.mkdir()
        (root / "VERSION_NUMBER").write_text("1.25.0")
    (assets / "onnxruntime/test/testdata").mkdir(parents=True)
    monkeypatch.setenv("ORT_PREBUILT_ROOT", str(sdk))
    monkeypatch.setenv("ORT_TEST_ASSETS_ROOT", str(assets))
    archive = tmp_path / "pinned.zip"
    _make_archive(archive, {"testdata/old.onnx": "pinned-version model"})
    models = tmp_path / "device/build/android-aarch64/Release/testdata"
    models.mkdir(parents=True)
    (models / "selected.onnx").write_text("keep")
    with pytest.raises(ValueError, match="rerun archive_testdata"):
        extract(archive, "android-aarch64", tmp_path / "device")
    assert (models / "selected.onnx").read_text() == "keep"
    assert not (models / "old.onnx").exists()


def test_extract_supports_tar_bz2(tmp_path):
    archive = tmp_path / "td.tar.bz2"
    src = tmp_path / "src"
    (src / "testdata").mkdir(parents=True)
    (src / "testdata" / "a.onnx").write_text("A")
    (src / "pytorch-converted").mkdir()
    (src / "pytorch-converted" / "b.pb").write_text("B")
    (src / "pytorch-operator").mkdir()
    (src / "pytorch-operator" / "c.pb").write_text("C")
    (src / "node").mkdir()
    (src / "node" / "d.pb").write_text("D")
    with tarfile.open(archive, "w:bz2") as tf:
        for p in src.glob("**/*"):
            if p.is_file():
                tf.add(p, str(p.relative_to(src)))
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    extract(archive=archive, target_platform="linux-aarch64_oe_gcc11_2", repo_root=repo_root)
    assert (repo_root / "build/linux-aarch64_oe_gcc11_2/Release/testdata/a.onnx").read_text() == "A"


def test_extract_cli_repo_root(tmp_path):
    """Verify --repo-root directs output to a custom location."""
    archive = tmp_path / "td.zip"
    _make_archive(archive, {"testdata/a.onnx": "A"})
    custom_root = tmp_path / "custom_root"
    custom_root.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).parent.parent / "extract_testdata.py"),
            "--target-platform",
            "linux-x86_64",
            "--archive",
            str(archive),
            "--repo-root",
            str(custom_root),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (custom_root / "build/linux-x86_64/Release/testdata/a.onnx").exists()


def test_extract_uses_release_release_for_multiconfig_windows(tmp_path):
    """When Release/Release/ already exists (multi-config VS build), testdata goes there."""
    archive = tmp_path / "td.zip"
    _make_archive(archive, {"testdata/a.onnx": "A", "node/d.pb": "D"})
    repo_root = tmp_path / "repo"
    # Simulate a previously-extracted per-arch archive that has Release/Release/ binaries.
    (repo_root / "build/windows-arm64/Release/Release").mkdir(parents=True)
    extract(archive=archive, target_platform="windows-arm64", repo_root=repo_root)
    # testdata must land inside Release/Release/, not Release/
    assert (repo_root / "build/windows-arm64/Release/Release/testdata/a.onnx").read_text() == "A"
    assert not (repo_root / "build/windows-arm64/Release/testdata").exists()
    # node is repo-root-relative; unaffected by multi-config detection
    assert (repo_root / "cmake/external/onnx/onnx/backend/test/data/node/d.pb").read_text() == "D"


@pytest.mark.parametrize("config", ("Release", "Debug", "RelWithDebInfo"))
@pytest.mark.parametrize("multi_config", (False, True))
def test_windows_arm64_extraction_task_consumes_selected_build(tmp_path, monkeypatch, config, multi_config):
    """Run the actual archive/testdata handoff, including its subprocess CLI and ordering."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    build_and_test = importlib.import_module("build_and_test")

    monkeypatch.setattr(build_and_test, "REPO_ROOT", tmp_path)
    script = tmp_path / "qcom/scripts/all/extract_testdata.py"
    script.parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).parent.parent / "extract_testdata.py", script)
    shutil.copyfile(Path(__file__).parent.parent / "ort_build_identity.py", script.with_name("ort_build_identity.py"))
    build = tmp_path / "build"
    build.mkdir()
    prefix = "" if config == "Release" else f"{config}-"
    binary_dir = f"{config}/{config}" if multi_config else config
    _make_archive(
        build / f"onnxruntime-tests-{prefix}windows-arm64.zip",
        {f"build/windows-arm64/{binary_dir}/onnxruntime_provider_test.exe": config},
    )
    _make_archive(
        build / "onnxruntime-testdata.zip",
        {f"{handle}/sentinel": handle for handle in MAPPING},
    )
    library = build_and_test.TaskLibrary(
        Path(sys.executable), tmp_path / "venv", config, None, None, None, None, False, False, False
    )
    plan = build_and_test.Plan()
    library.extract_ort_windows_arm64(plan)
    plan.for_each(lambda _name, task: task.run_task())

    binaries = build / "windows-arm64" / binary_dir
    assert (binaries / "onnxruntime_provider_test.exe").read_text() == config
    for handle, mapping in MAPPING.items():
        assert (tmp_path / mapping.format(plat="windows-arm64", config=binary_dir) / "sentinel").read_text() == handle
    if multi_config:
        assert not (build / "windows-arm64" / config / "testdata").exists()
    if config != "Release":
        assert not (build / "windows-arm64/Release").exists()
