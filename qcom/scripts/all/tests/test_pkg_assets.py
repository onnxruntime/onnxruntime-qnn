# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Check archive names against CMake's configured target, without compiling ORT."""

import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "tools/ci_build"))

import pkg_assets  # noqa: E402


def configure_target(build_dir, processor, windows=False, apple_archs=None):
    cmake = os.environ.get("CMAKE_EXECUTABLE") or shutil.which("cmake")
    if not cmake:
        pytest.skip("CMake is required to exercise target detection")
    build_dir.mkdir(parents=True, exist_ok=True)
    script = build_dir / "detect-target.cmake"
    lines = [
        f'set(CMAKE_BINARY_DIR "{build_dir.as_posix()}")',
        f'set(CMAKE_SYSTEM_PROCESSOR "{processor}")',
        f"set(MSVC {'ON' if windows else 'OFF'})",
    ]
    if apple_archs is not None:
        lines.extend(["set(APPLE ON)", f'set(CMAKE_OSX_ARCHITECTURES "{apple_archs}")'])
    lines.append(f'include("{(REPO_ROOT / "cmake/detect_onnxruntime_target_platform.cmake").as_posix()}")')
    script.write_text("\n".join(lines), encoding="utf-8")
    subprocess.run([cmake, "-P", str(script)], check=True, capture_output=True, text=True)


@pytest.fixture
def source(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "VERSION_NUMBER").write_text("2.10.0\n")
    return source


@pytest.mark.parametrize(
    "system,processor,explicit,expected_arch,multi_config",
    [
        ("Linux", "aarch64", None, "aarch64", False),
        ("Linux", "x86_64", None, "x64", False),
        ("Linux", "riscv64", None, "riscv64", False),
        ("Windows", "ARM64", None, "arm64", False),
        ("Windows", "ARM64EC", None, "arm64ec", True),
        ("Windows", "ARM64EC", "arm64x", "arm64x", True),
        ("Windows", "x64", "x86", "x86", False),
        ("Darwin", "arm64", None, "arm64", False),
    ],
)
def test_archive_uses_configured_target_on_x64_host(
    source, tmp_path, monkeypatch, system, processor, explicit, expected_arch, multi_config
):
    build = tmp_path / "build"
    config = "Release"
    configure_target(build / config, processor, windows=system == "Windows")
    cwd = build / config / (config if multi_config else "")
    cwd.mkdir(parents=True, exist_ok=True)
    library = "onnxruntime_providers_qnn.dll" if system == "Windows" else "libonnxruntime_providers_qnn.so"
    (cwd / library).write_bytes(b"provider")
    monkeypatch.setattr(pkg_assets, "is_windows", lambda: system == "Windows")
    monkeypatch.setattr(pkg_assets.platform, "system", lambda: system)
    monkeypatch.setattr(pkg_assets.platform, "machine", lambda: "AMD64")
    archives = pkg_assets.build_archive_asset(source, build, [config], use_ninja=not multi_config, target_arch=explicit)
    extension = ".zip" if system == "Windows" else ".tgz"
    platform = "win" if system == "Windows" else system.lower()
    assert archives == [cwd / "dist" / f"onnxruntime-qnn-2.10.0-{platform}-{expected_arch}{extension}"]
    if system == "Windows":
        with zipfile.ZipFile(archives[0]) as package:
            assert package.read(library) == b"provider"
    else:
        with tarfile.open(archives[0]) as package:
            assert package.extractfile(library).read() == b"provider"


def test_linux_archives_remain_distinct_after_flat_upload(source, tmp_path, monkeypatch):
    monkeypatch.setattr(pkg_assets, "is_windows", lambda: False)
    monkeypatch.setattr(pkg_assets.platform, "system", lambda: "Linux")
    monkeypatch.setattr(pkg_assets.platform, "machine", lambda: "x86_64")
    archives = []
    for processor in ("aarch64", "x86_64"):
        build = tmp_path / processor
        configure_target(build / "Release", processor)
        (build / "Release/libonnxruntime_providers_qnn.so").write_bytes(processor.encode())
        archives.extend(pkg_assets.build_archive_asset(source, build, ["Release"], use_ninja=True))
    uploaded = {archive.name: archive for archive in archives}
    assert len(uploaded) == 2
    for processor, name in (("aarch64", "aarch64"), ("x86_64", "x64")):
        with tarfile.open(uploaded[f"onnxruntime-qnn-2.10.0-linux-{name}.tgz"]) as package:
            assert package.extractfile("libonnxruntime_providers_qnn.so").read() == processor.encode()


@pytest.mark.parametrize("explicit,expected", [(None, "arm64ec"), ("arm64x", "arm64x")])
def test_pdb_archive_uses_same_target_rules(source, tmp_path, monkeypatch, explicit, expected):
    build = tmp_path / "build"
    configure_target(build / "Release", "ARM64EC", windows=True)
    cwd = build / "Release/Release"
    cwd.mkdir()
    (cwd / "onnxruntime_providers_qnn.pdb").write_bytes(b"symbols")
    monkeypatch.setattr(pkg_assets, "is_windows", lambda: True)
    monkeypatch.setattr(pkg_assets.platform, "system", lambda: "Windows")
    monkeypatch.setattr(pkg_assets.platform, "machine", lambda: "AMD64")
    archive = pkg_assets.build_pdb_archive_asset(source, build, ["Release"], target_arch=explicit)[0]
    assert archive.name == f"onnxruntime-qnn-2.10.0-win-{expected}-pdb.zip"
    with zipfile.ZipFile(archive) as package:
        assert package.read("onnxruntime_providers_qnn.pdb") == b"symbols"


def test_reconfigure_replaces_target_and_removes_stale_unknown_target(tmp_path):
    configure_target(tmp_path, "aarch64")
    metadata = tmp_path / "onnxruntime_target_platform.txt"
    assert metadata.read_text().strip() == "aarch64"
    configure_target(tmp_path, "x86_64")
    assert metadata.read_text().strip() == "x86_64"
    configure_target(tmp_path, "arm64", apple_archs="arm64;x86_64")
    assert not metadata.exists()


@pytest.mark.parametrize("target", ["", " ", "../../other", "aarch64;x86_64", "aarch64\nx86_64"])
def test_invalid_target_metadata_is_rejected(tmp_path, target):
    config = tmp_path / "Release"
    config.mkdir()
    (config / "onnxruntime_target_platform.txt").write_text(target)
    with pytest.raises(ValueError, match="Invalid archive target architecture"):
        pkg_assets._resolve_archive_target_arch(tmp_path, "Release", None)


def test_legacy_build_and_explicit_override(source, tmp_path, monkeypatch):
    monkeypatch.setattr(pkg_assets.platform, "system", lambda: "Linux")
    monkeypatch.setattr(pkg_assets.platform, "machine", lambda: "x86_64")
    target = pkg_assets._resolve_archive_target_arch(tmp_path, "Debug", None)
    assert pkg_assets._compute_archive_name(source, ".dev20261217", "extra", ".tgz", target, "Debug") == (
        "onnxruntime-qnn-2.10.0.dev20261217-extra-Debug-linux-x64.tgz"
    )
    assert pkg_assets._resolve_archive_target_arch(tmp_path, "Debug", "arm64") == "arm64"
    assert pkg_assets._compute_archive_name(source, "", None, ".tgz", "arm64") == (
        "onnxruntime-qnn-2.10.0-linux-aarch64.tgz"
    )
