#!/usr/bin/env python3
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Produce the per-arch test archive: binaries + scripts only (testdata moved to a separate archive)."""

import argparse
import io
import json
import logging
import platform
import re
import tarfile
import zipfile
from pathlib import Path

from ort_build_identity import RUNTIME_VERSION_FILE

QCOM_ROOT = Path(__file__).parent.parent.parent
REPO_ROOT = QCOM_ROOT.parent

_TARGET_PLATFORMS = (
    "android-aarch64",
    "linux-x86_64",
    "linux-x86_64_ubuntu_22_04",
    "linux-x86_64_ubuntu_22_04-internal-symbols",
    "linux-aarch64_manylinux_2_34",
    "linux-aarch64_manylinux_2_34-internal-symbols",
    "linux-aarch64_oe_gcc11_2",
    "windows-arm64",
    "windows-arm64-internal-symbols",
    "windows-arm64ec",
    "windows-arm64x",
    "windows-x86_64",
    "windows-x86_64-internal-symbols",
)

# Top-level files inside Release/ accepted purely by extension or exact name.
_TOP_LEVEL_EXT_RE = re.compile(r"\.(dll|exe|cat|so|so\.[0-9.]+)$")
_TOP_LEVEL_EXACT_NAMES = {
    "CTestTestfile.cmake",
    "run_tests.ps1",
    "run_tests.sh",
    "ctest",
    "ctest.exe",
    "python_test_files.txt",
    "custom_op_policy.txt",
}
_TOP_LEVEL_PYTHON_TEST_RE = re.compile(r"^onnxruntime_test_python.*\.py$")
_QCOM_SCRIPTS_RE = re.compile(r"^qcom/scripts/")
_CUSTOM_OP_RE = re.compile(r"^custom_op/")
_QUANTIZATION_RE = re.compile(r"^quantization/")
_PROVIDERS_QNN_RE = re.compile(r".*onnxruntime_providers_qnn[^/]*\.(so|so\.[0-9.]+|dll)$")
# AAR-build APKs consumed by qcom/scripts/linux/appium/tests/test_aar.py. These live under
# java/androidtest/android/app/build/outputs/apk/{debug,androidTest/debug}/ and are only
# produced when the Android build runs with -BuildAar/build_aar=true.
_AAR_APK_RE = re.compile(r"^java/androidtest/.*\.apk$")

# Drop __pycache__ and .pytest_cache unconditionally.
_ALWAYS_REJECT_RE = re.compile(r".*/(__pycache__|\.pytest_cache)/")

_LINUX_HANDOFF_TARGETS = {
    "linux-x86_64_ubuntu_22_04-internal-symbols",
    "linux-aarch64_manylinux_2_34-internal-symbols",
}

# Microsoft Visual C++ runtime DLLs that onnxruntime.dll (from upstream MS prebuilt) imports.
# Bundled into the Windows test archive so QA machines don't need vc_redist preinstalled.
# Verified against the v1.26.0 prebuilt PE import tables: x64 onnxruntime.dll imports all four;
# arm64 imports msvcp140/msvcp140_1/vcruntime140 (no vcruntime140_1). The regex bundles whatever
# the redist provides; _MSVC_REDIST_REQUIRED is the per-arch completeness floor the loader needs.
_MSVC_REDIST_FILE_RE = re.compile(r"^(msvcp140|vcruntime140)(_1)?\.dll$", re.IGNORECASE)
# Per-arch minimum the loader needs to bring up onnxruntime.dll on a clean machine. x64 additionally
# imports vcruntime140_1.dll; arm64 (and arm64ec/arm64x, which load the native ARM64 CRT) does not.
# Keys mirror _MSVC_REDIST_ARCH_SUBDIR so the guard's promise ("won't fail to load onnxruntime.dll")
# holds per arch rather than against a lowest-common-denominator floor that under-covers x64.
_MSVC_REDIST_REQUIRED = {
    "windows-x86_64": ("msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll"),
    "windows-arm64": ("msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll"),
    "windows-arm64ec": ("msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll"),
    "windows-arm64x": ("msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll"),
}

# Map per-arch target_platform to the redist subdirectory under VCToolsRedistDir.
# arm64ec and arm64x both load the native ARM64 CRT (arm64ec/arm64 share the ARM64 runtime;
# x64 code in the process is emulated), and Microsoft ships no arm64ec redist folder.
# Keys mirror the argparse --target-platform choices for the windows-* archive targets. The
# transient "windows-arm64-x-slice" build dir (BuildAsX + Arch=arm64) never runs archive mode
# — only the arm64ec slice does, as windows-arm64x — so it is intentionally absent here.
_MSVC_REDIST_ARCH_SUBDIR = {
    "windows-x86_64": "x64",
    "windows-arm64": "arm64",
    "windows-arm64ec": "arm64",
    "windows-arm64x": "arm64",
}


class PerArchAcceptRules:
    """Accept-list filter for per-arch test archive contents.

    Two surfaces:
      - top-level (Release/<file>): extension / exact name / exec-bit
      - subpath (under Release/<subdir>/...): full pattern matching
    """

    def accept_top_level(self, name: str) -> bool:
        if _TOP_LEVEL_EXT_RE.search(name):
            return True
        if name in _TOP_LEVEL_EXACT_NAMES:
            return True
        if _TOP_LEVEL_PYTHON_TEST_RE.match(name):
            return True
        return False

    def accept_top_level_with_path(self, path: Path) -> bool:
        """For Linux/Android: extension-less executables (+x) are test runners."""
        if self.accept_top_level(path.name):
            return True
        if not path.is_file():
            return False
        if "." in path.name:
            return False
        try:
            return bool(path.stat().st_mode & 0o111)
        except OSError:
            return False

    def accept_repo_relative(self, rel: Path) -> bool:
        """For files under build/<plat>/Release/<subdir>/... or qcom/scripts/...
        The caller strips build/<plat>/Release/ prefix for subdir paths."""
        s = rel.as_posix()
        if _QCOM_SCRIPTS_RE.match(s):
            return True
        if _CUSTOM_OP_RE.match(s):
            return True
        if _QUANTIZATION_RE.match(s):
            return True
        if _PROVIDERS_QNN_RE.match(s):
            return True
        if _AAR_APK_RE.match(s):
            return True
        return False


def _iter_release_files(release_dir: Path):
    is_windows = platform.system() == "Windows"
    for p in release_dir.glob("**/*"):
        # Check is_symlink() first: on Windows is_file() raises on some symlinks.
        if is_windows and p.is_symlink():
            continue
        if not p.is_file():
            continue
        if _ALWAYS_REJECT_RE.search(p.as_posix()):
            continue
        yield p


def _iter_qcom_scripts(repo_root: Path):
    for p in (repo_root / "qcom" / "scripts").glob("**/*"):
        if not p.is_file():
            continue
        if _ALWAYS_REJECT_RE.search(p.as_posix()):
            continue
        yield p


def _iter_msvc_redist(vc_redist_dir: Path, target_platform: str):
    """Yield MSVC redistributable DLLs (msvcp140*.dll, vcruntime140*.dll) for the target arch.

    vc_redist_dir is VCToolsRedistDir, e.g.
    'C:/Program Files/Microsoft Visual Studio/2022/Enterprise/VC/Redist/MSVC/14.40.33807'.
    Under it, each arch has a 'Microsoft.VC<NNN>.CRT' folder holding the runtime DLLs.
    """
    arch_subdir = _MSVC_REDIST_ARCH_SUBDIR.get(target_platform.removesuffix("-internal-symbols"))
    if arch_subdir is None:
        logging.warning("No MSVC redist arch mapping for %s; no redist DLLs found.", target_platform)
        return
    arch_root = vc_redist_dir / arch_subdir
    if not arch_root.is_dir():
        logging.warning("MSVC redist arch dir not found: %s; no redist DLLs found.", arch_root)
        return
    crt_dirs = list(arch_root.glob("Microsoft.VC*.CRT"))
    if not crt_dirs:
        logging.warning("No Microsoft.VC*.CRT folder under %s; no redist DLLs found.", arch_root)
        return

    # A side-by-side toolset install can expose multiple CRT version folders. Bundle only the
    # highest so the archive never carries duplicate-named DLL entries. Sort on the numeric VC
    # version (e.g. Microsoft.VC143.CRT -> 143), not lexicographically, so VC9 < VC143.
    def _crt_version(p: Path) -> int:
        m = re.search(r"Microsoft\.VC(\d+)\.CRT", p.name)
        return int(m.group(1)) if m else -1

    crt_dir = max(crt_dirs, key=_crt_version)
    for p in crt_dir.iterdir():
        if p.is_file() and _MSVC_REDIST_FILE_RE.match(p.name):
            yield p


def _add_msvc_redist(zf: zipfile.ZipFile, vc_redist_dir: Path | None, target_platform: str, arc_root: Path) -> None:
    """Write the target arch's MSVC redist DLLs into the zip under arc_root. No-op when unset.

    Fails loudly when vc_redist_dir is supplied but the expected runtime DLLs can't be bundled:
    a silently-incomplete archive fails to load onnxruntime.dll on a clean QA machine, which is
    exactly what this bundling exists to prevent. This mirrors Get-VcRedistDir, which throws.
    """
    if vc_redist_dir is None:
        return
    bundled = set()
    for p in _iter_msvc_redist(vc_redist_dir, target_platform):
        zf.write(p, str(arc_root / p.name))
        bundled.add(p.name.lower())
    required = _MSVC_REDIST_REQUIRED.get(target_platform.removesuffix("-internal-symbols"), ())
    missing = {n.lower() for n in required} - bundled
    if missing:
        raise RuntimeError(
            f"MSVC redist bundling for {target_platform} is incomplete (missing {sorted(missing)}) "
            f"under {vc_redist_dir}. The test archive would fail to load onnxruntime.dll on a clean "
            f"machine. Check the VC redist install and the arch mapping."
        )


def _select_release_entries(release_dir: Path, rules: PerArchAcceptRules, repo_root: Path = REPO_ROOT):
    """Yield (filesystem_path, arcname_relative_to_REPO_ROOT) for accepted Release/ files."""
    policy = release_dir / "custom_op_policy.txt"
    include_custom_op = not policy.is_file() or policy.read_text().strip() != "OFF"
    for p in _iter_release_files(release_dir):
        rel_to_release = p.relative_to(release_dir)
        if not include_custom_op and rel_to_release.parts[0] == "custom_op":
            continue
        if rel_to_release.parent == Path("."):
            # Top-level under Release/
            if rules.accept_top_level_with_path(p):
                yield p, p.relative_to(repo_root)
        else:
            if rules.accept_repo_relative(rel_to_release):
                yield p, p.relative_to(repo_root)


def _add_runtime_version(
    archive, release_dir: Path, config: str, repo_root: Path, *, include_source_version: bool = False
) -> None:
    """Record the producer ORT version from its prebuilt snapshot or source tree."""
    marker = release_dir.parent / f"ort-build-identity-{config}.txt"
    version_name = RUNTIME_VERSION_FILE
    sdk = json.loads(marker.read_text(encoding="utf-8"))["sdk"] if marker.is_file() else None
    if sdk is not None:
        if not sdk["version"]:
            raise ValueError("Prebuilt test archive requires a successful build with an ORT SDK version.")
        version = sdk["version"]
    elif include_source_version:
        # The prebuilt stamp also enables testdata identity validation. Source
        # archives retain the legacy testdata contract and use a routing-only file.
        version_name = "ort-source-version.txt"
        source_version = release_dir / "_deps/ort_core-src/VERSION_NUMBER"
        if not source_version.is_file():
            return
        version = source_version.read_text(encoding="utf-8").strip()
        if not version:
            return
    else:
        return
    name = (release_dir.relative_to(repo_root) / version_name).as_posix()
    content = version.encode("utf-8")
    if isinstance(archive, zipfile.ZipFile):
        archive.writestr(name, content)
    else:
        info = tarfile.TarInfo(name)
        info.size = len(content)
        archive.addfile(info, io.BytesIO(content))


def archive_linux(target_platform: str, config: str = "Release", repo_root: Path = REPO_ROOT) -> None:
    build_root = repo_root / "build"
    archive_path = build_root / f"onnxruntime-tests-{target_platform}.tar.bz2"
    if config != "Release":
        archive_path = build_root / f"onnxruntime-tests-{config}-{target_platform}.tar.bz2"
    release_dir = build_root / target_platform / config
    rules = PerArchAcceptRules()

    # Test-only CustomOp preparation checks this parent stamp against the local
    # SDK. Retain it with the prepared assets so a clean consumer can validate
    # the same SDK after producer cleanup.
    sdk_stamp = None
    custom_op_identity = release_dir / "custom_op/sdk-identity.json"
    policy = release_dir / "custom_op_policy.txt"
    if custom_op_identity.is_file() and (not policy.is_file() or policy.read_text().strip() != "OFF"):
        sdk_stamp = release_dir.parent / f"qairt-sdk-identity-{config}.json"
        if not sdk_stamp.is_file():
            raise ValueError(f"Missing CustomOp build SDK identity: {sdk_stamp}")
        if json.loads(sdk_stamp.read_text()) != json.loads(custom_op_identity.read_text()):
            raise ValueError("CustomOp assets and build must use the same QAIRT SDK identity")

    archive_path.unlink(missing_ok=True)
    logging.info(f"Creating per-arch archive at {archive_path}")
    with tarfile.open(archive_path, "w:bz2") as tf:
        portable_identity = target_platform in _LINUX_HANDOFF_TARGETS
        _add_runtime_version(tf, release_dir, config, repo_root, include_source_version=portable_identity)
        # The native manylinux ARM64 production test runner also consumes this archive.
        if portable_identity or target_platform == "linux-aarch64_manylinux_2_34":
            manifest = release_dir / "qairt-sdk.yaml"
            if manifest.is_file():
                tf.add(manifest, manifest.relative_to(repo_root).as_posix())
        if sdk_stamp is not None:
            tf.add(sdk_stamp, str(sdk_stamp.relative_to(repo_root)))
        for fs, arc in _select_release_entries(release_dir, rules, repo_root):
            tf.add(fs, str(arc))
        for p in _iter_qcom_scripts(repo_root):
            tf.add(p, str(p.relative_to(repo_root)))


def archive_windows(
    target_platform: str,
    config: str = "Release",
    repo_root: Path = REPO_ROOT,
    vc_redist_dir: Path | None = None,
) -> None:
    build_root = repo_root / "build"
    archive_path = build_root / f"onnxruntime-tests-{target_platform}.zip"
    if config != "Release":
        archive_path = build_root / f"onnxruntime-tests-{config}-{target_platform}.zip"
    release_dir = build_root / target_platform / config
    rules = PerArchAcceptRules()
    # Native ARM64 production validation reads the configured SDK from this archive.
    manifest = release_dir / "qairt-sdk.yaml"
    include_manifest = target_platform == "windows-arm64" and manifest.is_file()

    # Multi-config generators (VS) nest config again: build/<plat>/Release/Release/
    if (release_dir / config).is_dir():
        nested = release_dir / config
        outer_keep = ["CTestTestfile.cmake", "ctest.exe", "run_tests.ps1"]
        if include_manifest:
            outer_keep.append(manifest.name)
        archive_path.unlink(missing_ok=True)
        logging.info(f"Creating per-arch archive at {archive_path}")
        with zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_DEFLATED) as zf:
            _add_runtime_version(zf, release_dir, config, repo_root)
            for name in outer_keep:
                src = release_dir / name
                if src.exists():
                    zf.write(src, str(src.relative_to(repo_root)))
            for fs, arc in _select_release_entries(nested, rules, repo_root):
                # arc is repo-relative (build/<plat>/<config>/<config>/...); rebuild it from
                # parts[3:] so entries stay rooted at build/<plat>/<config>/, preserving the
                # doubled <config>/<config>/ dir the VS multi-config generator produces.
                outer_arc = Path("build") / target_platform / config / Path(*arc.parts[3:])
                zf.write(fs, str(outer_arc))
            for p in _iter_qcom_scripts(repo_root):
                zf.write(p, str(p.relative_to(repo_root)))
            # Binaries (incl. onnxruntime.dll) land under build/<plat>/<config>/<config>/ in this
            # layout; the redist must co-locate there or the loader won't find it on a clean machine.
            _add_msvc_redist(zf, vc_redist_dir, target_platform, Path("build") / target_platform / config / config)
        return

    archive_path.unlink(missing_ok=True)
    logging.info(f"Creating per-arch archive at {archive_path}")
    with zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_DEFLATED) as zf:
        _add_runtime_version(zf, release_dir, config, repo_root)
        if include_manifest:
            zf.write(manifest, manifest.relative_to(repo_root).as_posix())
        for fs, arc in _select_release_entries(release_dir, rules, repo_root):
            zf.write(fs, str(arc))
        for p in _iter_qcom_scripts(repo_root):
            zf.write(p, str(p.relative_to(repo_root)))
        # Single-config (Ninja): binaries live directly under build/<plat>/<config>/.
        _add_msvc_redist(zf, vc_redist_dir, target_platform, Path("build") / target_platform / config)


def archive_android(target_platform: str, config: str, qairt_sdk_root: Path, repo_root: Path = REPO_ROOT) -> None:
    """Like archive_linux but also includes QNN aarch64-android + hexagon libs from QAIRT SDK."""
    build_root = repo_root / "build"
    archive_path = build_root / f"onnxruntime-tests-{target_platform}.zip"
    release_dir = build_root / target_platform / config
    rules = PerArchAcceptRules()

    archive_path.unlink(missing_ok=True)
    logging.info(f"Creating per-arch archive at {archive_path}")
    with zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_DEFLATED) as zf:
        _add_runtime_version(zf, release_dir, config, repo_root)
        for fs, arc in _select_release_entries(release_dir, rules, repo_root):
            zf.write(fs, str(arc))
        for p in _iter_qcom_scripts(repo_root):
            zf.write(p, str(p.relative_to(repo_root)))
        qairt_accept_re = re.compile(r".*/(aarch64-android|hexagon-v.+)/.*")
        for p in (qairt_sdk_root / "lib").glob("**/*"):
            if p.is_file() and qairt_accept_re.match(p.as_posix()):
                zf.write(p, str(p.relative_to(qairt_sdk_root)))


if __name__ == "__main__":
    log_format = "[%(asctime)s] [archive_tests.py] [%(levelname)s] %(message)s"
    logging.basicConfig(level=logging.DEBUG, format=log_format, force=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="Release", choices=["Debug", "Release", "RelWithDebInfo"])
    parser.add_argument(
        "--target-platform",
        required=True,
        choices=_TARGET_PLATFORMS,
    )
    parser.add_argument("--qairt-sdk-root", type=Path, required=True)
    parser.add_argument(
        "--vc-redist-dir",
        type=Path,
        default=None,
        help=(
            "VCToolsRedistDir on Windows. When set, msvcp140*.dll and vcruntime140*.dll for the "
            "target arch are bundled into the Windows test archive alongside onnxruntime.dll."
        ),
    )
    args = parser.parse_args()

    if args.target_platform.startswith("android-"):
        archive_android(args.target_platform, args.config, args.qairt_sdk_root)
    elif args.target_platform.startswith("linux-"):
        archive_linux(args.target_platform, args.config)
    elif args.target_platform.startswith("windows-"):
        archive_windows(args.target_platform, args.config, vc_redist_dir=args.vc_redist_dir)
    else:
        raise ValueError(f"Unknown platform {args.target_platform}.")
