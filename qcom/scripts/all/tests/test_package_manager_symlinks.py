# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import os
import stat
import subprocess
import zipfile
from pathlib import Path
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
