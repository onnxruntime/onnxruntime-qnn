# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import os
import stat
import subprocess
import zipfile
from types import SimpleNamespace

import package_manager
import pytest
from package_manager import PackageManager

BIN = "Hexagon_SDK/6.5.0.0/tools/HEXAGON_Tools/19.0.07/Tools/bin"


@pytest.fixture
def sdk_archive(tmp_path, monkeypatch):
    archive = tmp_path / "sdk.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(f"{BIN}/clang-19", '#!/bin/sh\necho "compiler $*"\n')
        for alias, target in (("hexagon-clang", "clang-19"), ("hexagon-clang++", "hexagon-clang")):
            info = zipfile.ZipInfo(f"{BIN}/{alias}")
            info.create_system = 3
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            z.writestr(info, target)
        # Relative directory links and dangling links must also survive.
        for alias, target in (("include-alias", "include"), ("future", "missing")):
            info = zipfile.ZipInfo(f"{BIN}/{alias}")
            info.create_system = 3
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            z.writestr(info, target)
        z.writestr(f"{BIN}/include/header.h", "header")
    calls = []

    def fetch(*args):
        calls.append(args)
        return archive

    monkeypatch.setattr(package_manager, "FileCache", lambda: SimpleNamespace(fetch=fetch))
    monkeypatch.setattr(package_manager, "AUTOPRUNE", False)
    monkeypatch.setattr(package_manager, "is_host_windows", lambda: False)
    return PackageManager("hexagon_linux_x86_64", tmp_path / "tools"), archive, calls


def check_compiler(package):
    binary = package.get_root_dir() / BIN
    for alias, target in (("hexagon-clang", "clang-19"), ("hexagon-clang++", "hexagon-clang")):
        assert (binary / alias).is_symlink()
        assert os.readlink(binary / alias) == target
    result = subprocess.run([str(binary / "hexagon-clang++"), "--version"], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "compiler --version"
    assert (binary / "include-alias/header.h").read_text() == "header"
    assert (binary / "future").is_symlink()


@pytest.mark.parametrize("legacy", [False, True])
def test_install_preserves_or_repairs_compiler_aliases(sdk_archive, legacy):
    package, archive, calls = sdk_archive
    if legacy:
        # Reproduce the original extractor and its chmod behavior in the cache.
        with zipfile.ZipFile(archive) as z:
            z.extractall(package.get_root_dir())
        for path in package.get_root_dir().rglob("*"):
            if path.is_file():
                path.chmod(0o755)
    package.install()
    check_compiler(package)
    assert len(calls) == 1
    package.install()
    assert len(calls) == 1  # A healthy installation requires no fetch/repair.
    check_compiler(package)


@pytest.mark.parametrize("entry,target", [("alias", "../outside"), ("../alias", "target"), ("/alias", "target")])
def test_zip_symlink_cannot_escape_package(tmp_path, entry, target):
    archive = tmp_path / "links.zip"
    with zipfile.ZipFile(archive, "w") as z:
        info = zipfile.ZipInfo(entry)
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        z.writestr(info, target)
    with zipfile.ZipFile(archive) as z, pytest.raises(ValueError, match="escapes the package"):
        PackageManager._PackageManager__restore_zip_symlinks(z, tmp_path / "package")


@pytest.mark.parametrize("escape", ["ancestor", "target", "chained-target"])
def test_zip_symlink_rejects_resolved_escape_without_mutation(tmp_path, escape):
    root = tmp_path / "package"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    sentinel = outside / "sentinel"
    sentinel.write_text("preserve outside")
    sentinel.chmod(0o600)
    (root / "redirect").symlink_to(outside, target_is_directory=True)
    entry, target = "alias", "redirect/sentinel"
    if escape == "ancestor":
        entry, target = "redirect/alias", "sentinel"
    elif escape == "chained-target":
        (root / "chain").symlink_to("redirect", target_is_directory=True)
        target = "chain/sentinel"
    alias = root / entry
    alias.write_text("preserve original alias")
    archive = tmp_path / "links.zip"
    with zipfile.ZipFile(archive, "w") as z:
        info = zipfile.ZipInfo(entry)
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        z.writestr(info, target)
    with zipfile.ZipFile(archive) as z, pytest.raises(ValueError, match="escapes the package"):
        PackageManager._PackageManager__restore_zip_symlinks(z, root)
    assert alias.read_text() == "preserve original alias"
    assert not alias.is_symlink()
    assert sentinel.read_text() == "preserve outside"
    assert stat.S_IMODE(sentinel.stat().st_mode) == 0o600
    assert os.readlink(root / "redirect") == str(outside)
    if escape == "chained-target":
        assert os.readlink(root / "chain") == "redirect"
    assert {path.name for path in outside.iterdir()} == (
        {"sentinel", "alias"} if escape == "ancestor" else {"sentinel"}
    )
    assert {path.name for path in root.iterdir()} == (
        {"redirect"}
        if escape == "ancestor"
        else {"redirect", "alias", "chain"}
        if escape == "chained-target"
        else {"redirect", "alias"}
    )


@pytest.mark.parametrize("windows", [False, True], ids=["posix", "windows-branch"])
@pytest.mark.parametrize("with_link", [False, True], ids=["regular-files", "symlink-entry"])
def test_generic_zip_install_and_cache_reuse(tmp_path, monkeypatch, windows, with_link):
    """Exercise public installation; the Windows branch runs with a simulated host."""
    archive = tmp_path / "tools.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("bin/tool", "tool contents")
        z.writestr("share/data.txt", "data contents")
        if with_link:
            info = zipfile.ZipInfo("bin/alias")
            info.create_system = 3
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            z.writestr(info, "tool")
    config = tmp_path / "packages.yml"
    config.write_text("generic-tool:\n  version: '1'\n  url: fixture.zip\n  sha256: fixture-checksum\n")
    calls = []

    def fetch(*args):
        calls.append(args)
        return archive

    monkeypatch.setattr(package_manager, "PACKAGE_CONFIG", config)
    monkeypatch.setattr(package_manager, "FileCache", lambda: SimpleNamespace(fetch=fetch))
    monkeypatch.setattr(package_manager, "AUTOPRUNE", False)
    monkeypatch.setattr(package_manager, "is_host_windows", lambda: windows)
    package = PackageManager("generic-tool", tmp_path / "tools")
    package.install()
    root = package.get_root_dir()
    assert (root / "bin/tool").read_text() == "tool contents"
    assert (root / "share/data.txt").read_text() == "data contents"
    assert stat.S_IMODE((root / "bin/tool").stat().st_mode) == 0o755
    if with_link:
        alias = root / "bin/alias"
        assert alias.is_symlink() == (not windows)
        if windows:
            # Preserve the existing Windows extractall behavior for Unix links.
            assert alias.read_text() == "tool"
        else:
            assert os.readlink(alias) == "tool"
            assert alias.read_text() == "tool contents"
    else:
        assert not (root / "bin/alias").exists()
    package.install()
    assert len(calls) == 1
    assert list((tmp_path / "tools").iterdir()) == [root]
