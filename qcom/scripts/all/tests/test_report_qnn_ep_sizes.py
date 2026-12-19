# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import io
import json
import subprocess
import sys
import tarfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pytest
from report_qnn_ep_sizes import PLATFORMS, collect_sizes


@pytest.fixture
def packages(tmp_path):
    for platform, suffix in PLATFORMS.items():
        # ARM64EC and ARM64X use the Windows multi-config Release/Release/dist layout.
        dist = (
            tmp_path
            / platform
            / "Release"
            / ("Release/dist" if platform in ("windows-arm64ec", "windows-arm64x") else "dist")
        )
        dist.mkdir(parents=True)
        archive = dist / (
            "onnxruntime-qnn-2.9.0-linux-x64.tgz"
            if suffix.endswith(".tgz")
            else f"onnxruntime-qnn-{suffix.replace('*', '2.9.0')}"
        )
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as package:
                package.writestr("onnxruntime_providers_qnn.dll", b"a" * 1000)
                package.writestr("QnnHtpPrepare.dll", b"a" * 2000)
        else:
            with tarfile.open(archive, "w:gz") as package:
                entry = tarfile.TarInfo("libonnxruntime_providers_qnn.so")
                entry.size = 1000
                package.addfile(entry, io.BytesIO(b"a" * 1000))
    return tmp_path


def test_uncompressed_sizes_exclude_pdb_debug_and_dependencies(packages):
    arm64 = packages / "windows-arm64"
    (arm64 / "Release/dist/onnxruntime-qnn-2.9.0-win-arm64-pdb.zip").write_bytes(b"ignored")
    (arm64 / "Debug/dist").mkdir(parents=True)
    (arm64 / "Debug/dist/onnxruntime-qnn-2.9.0-Debug-win-arm64.zip").write_bytes(b"ignored")
    (arm64 / "RelWithDebInfo/dist").mkdir(parents=True)
    (arm64 / "RelWithDebInfo/dist/onnxruntime-qnn-2.9.0-RelWithDebInfo-win-arm64.zip").write_bytes(b"ignored")
    rows = collect_sizes(packages)
    assert [row["platform"] for row in rows] == list(PLATFORMS)
    assert all(row["size_bytes"] == 1000 for row in rows)


@pytest.mark.parametrize("archive_arch", ["aarch64", "x64"])
def test_linux_platform_comes_from_directory_when_archive_names_overlap(packages, archive_arch):
    platform = "linux-aarch64_manylinux_2_34"
    original = next((packages / platform / "Release/dist").glob("*.tgz"))
    archive = original.rename(original.with_name(f"onnxruntime-qnn-2.9.0-linux-{archive_arch}.tgz"))
    with tarfile.open(archive, "w:gz") as package:
        entry = tarfile.TarInfo("lib/libonnxruntime_providers_qnn.so")
        entry.size = 2000
        package.addfile(entry, io.BytesIO(b"a" * 2000))
    rows = {row["platform"]: row for row in collect_sizes(packages)}
    assert rows[platform]["size_bytes"] == 2000
    assert rows["linux-x86_64_ubuntu_22_04"]["size_bytes"] == 1000
    assert rows[platform]["archive"] == archive.name


@pytest.mark.parametrize(
    "problem", ["missing_archive", "duplicate_archive", "missing_library", "duplicate_library", "empty_library"]
)
def test_invalid_package_fails(packages, problem):
    archive = next((packages / "windows-arm64/Release").rglob("*.zip"))
    if problem == "missing_archive":
        archive.unlink()
    elif problem == "duplicate_archive":
        archive.with_name(archive.name.replace("2.9.0", "2.8.0")).write_bytes(archive.read_bytes())
    else:
        with zipfile.ZipFile(archive, "w") as package:
            if problem != "missing_library":
                package.writestr("onnxruntime_providers_qnn.dll", b"" if problem == "empty_library" else b"a")
            if problem == "duplicate_library":
                package.writestr("nested/onnxruntime_providers_qnn.dll", b"b")
    with pytest.raises(ValueError, match="expected one"):
        collect_sizes(packages)


@pytest.mark.parametrize("qa_tag", ["nightly-2026-12-17-test", "qairt-ci-release-2.9.0-test"])
def test_cli_records_one_snapshot_without_history_or_other_reports(packages, monkeypatch, qa_tag):
    monkeypatch.setenv("GITHUB_SHA", "abc123")
    monkeypatch.setenv("GITHUB_REF", "refs/heads/test")
    summary = packages / "job-summary.md"
    summary.write_text("Existing summary\n")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    script = Path(__file__).resolve().parents[1] / "report_qnn_ep_sizes.py"
    before = datetime.now(timezone.utc)
    result = subprocess.run(
        [sys.executable, str(script), "--build-dir", str(packages), "--qa-tag", qa_tag],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads((packages / "qnn-ep-sizes.json").read_text(encoding="utf-8"))
    assert set(report) == {"qa_tag", "date", "generated_at", "commit_sha", "ref", "ep_version", "sizes"}
    assert report["qa_tag"] == qa_tag
    assert report["commit_sha"] == "abc123"
    assert report["ref"] == "refs/heads/test"
    assert report["ep_version"] == (script.parents[3] / "VERSION_NUMBER").read_text().strip()
    generated = datetime.fromisoformat(report["generated_at"])
    assert before <= generated <= datetime.now(timezone.utc)
    assert report["date"] == generated.date().isoformat()
    assert report["sizes"] == collect_sizes(packages)
    assert len(report["sizes"]) == 6
    assert summary.read_text() == "Existing summary\n"
    assert not (packages / "qnn-ep-sizes.html").exists()
    assert not (packages / "qnn-ep-sizes.md").exists()
    assert "::warning::" not in result.stdout


def test_cli_missing_platform_does_not_write_incomplete_snapshot(packages):
    next((packages / "windows-arm64/Release").rglob("*.zip")).unlink()
    script = Path(__file__).resolve().parents[1] / "report_qnn_ep_sizes.py"
    result = subprocess.run(
        [sys.executable, str(script), "--build-dir", str(packages), "--qa-tag", "nightly-test"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "windows-arm64: expected one Release archive, found 0" in result.stderr
    assert not (packages / "qnn-ep-sizes.json").exists()
