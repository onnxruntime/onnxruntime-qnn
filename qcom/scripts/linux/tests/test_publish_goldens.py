# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Hermetic publisher contract tests for snapshot-golden artifacts."""

import json
import os
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "publish_goldens.sh"
QAIRT_VERSION = "2.50.40"
ORT_VERSION = "1.30.0"
REPO = "test-repo"
SUBPATH = "ci/snapshot-goldens-pr923-test"
GOLDEN_PROFILE = "linux-x86_64-htp-simulator"


def write_executable(path: Path, content: str) -> None:
    path.write_text(content)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def create_publisher_inputs(tmp_path: Path) -> tuple[Path, Path]:
    qairt_root = tmp_path / "qairt"
    qairt_root.mkdir()
    (qairt_root / "sdk.yaml").write_text(f"version: {QAIRT_VERSION}\n")

    ort_root = tmp_path / "ort"
    ort_root.mkdir()
    (ort_root / "VERSION_NUMBER").write_text(f"{ORT_VERSION}\n")

    build_dir = tmp_path / "build"
    bin_dir = build_dir / "RelWithDebInfo"
    bin_dir.mkdir(parents=True)
    provider_test = bin_dir / "onnxruntime_provider_test"
    provider_test.touch()
    provider_test.chmod(provider_test.stat().st_mode | stat.S_IXUSR)
    (bin_dir / "CMakeCache.txt").write_text(
        f"onnxruntime_QNN_HOME:PATH={qairt_root}\nonnxruntime_ORT_HOME:PATH={ort_root}\n"
    )

    results_dir = bin_dir / "snapshot_accuracy_results"
    results_dir.mkdir()
    (results_dir / "accuracy_results.json").write_text(
        json.dumps(
            {
                "testsuites": [
                    {
                        "name": f"QnnAcc_{group}_AccuracyTest",
                        "testsuite": [{"result": result, "status": "RUN", "failures": []}],
                    }
                    for group, result in (
                        ("Clip", "COMPLETED"),
                        ("Flatten", "SKIPPED"),
                        ("Inverse", "COMPLETED"),
                        ("Tile", "COMPLETED"),
                    )
                ]
            }
        )
    )

    golden_dir = tmp_path / "goldens"
    for tier, op in (
        ("snapshot", "clip"),
        ("snapshot", "flatten"),
        ("snapshot", "inverse_op"),
        ("session_snapshot", "inverse_op"),
        ("snapshot", "tile"),
    ):
        golden_file = golden_dir / tier / "builder" / "opbuilder" / op / "Case.json"
        golden_file.parent.mkdir(parents=True)
        golden_file.write_text("{}")
    return build_dir, golden_dir


@pytest.mark.parametrize("profile", [GOLDEN_PROFILE, "windows-arm64-htp-v73"])
def test_publish_sidecars_match_zip_manifest_and_upload_in_order(tmp_path: Path, profile: str) -> None:
    build_dir, golden_dir = create_publisher_inputs(tmp_path)
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    upload_log = tmp_path / "uploads.txt"
    fake_store = tmp_path / "store"
    write_executable(
        fake_bin / "jf",
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        '[ "$1" = "rt" ] && [ "$2" = "upload" ] && [ "$3" = "--flat" ]\n'
        'printf "%s\\n" "$5" >> "${FAKE_JF_UPLOAD_LOG}"\n'
        'destination="${FAKE_JF_STORE}/$5"\n'
        'mkdir -p "$(dirname "${destination}")"\n'
        'cp "$4" "${destination}"\n',
    )
    write_executable(fake_bin / "zip", "#!/usr/bin/env bash\nexit 99\n")

    env = os.environ.copy()
    env.update(
        {
            "BUILD_ARTIFACTORY_REPO": REPO,
            "JF_URL": "https://example.invalid/artifactory",
            "JF_ACCESS_TOKEN": "test-token",
            "FAKE_JF_UPLOAD_LOG": str(upload_log),
            "FAKE_JF_STORE": str(fake_store),
            "PATH": f"{fake_bin}{os.pathsep}{env['PATH']}",
            "GITHUB_RUN_ID": "12345",
            "GITHUB_RUN_ATTEMPT": "1",
        }
    )
    if profile == "windows-arm64-htp-v73":
        # Reproduce Windows Python output as captured by Git Bash: only the final line has no CR.
        windows_python = fake_bin / "windows-python"
        write_executable(
            windows_python,
            "#!/usr/bin/env bash\n"
            "set -o pipefail\n"
            'if [[ "$1" == */filter_accuracy_pass_groups.py ]]; then\n'
            '    "$TEST_PUBLISH_PYTHON" "$@" | sed \'$!s/$/\\r/\'\n'
            "else\n"
            '    exec "$TEST_PUBLISH_PYTHON" "$@"\n'
            "fi\n",
        )
        env.update({"PYTHON_BIN": str(windows_python), "TEST_PUBLISH_PYTHON": sys.executable})
    else:
        env["PYTHON_BIN"] = sys.executable

    result = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            f"--build-dir={build_dir}",
            f"--golden-dir={golden_dir}",
            f"--repo-subpath={SUBPATH}",
            f"--golden-profile={profile}",
            "--skip-regen",
            "--publish",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode == 0, result.stderr
    uploads = upload_log.read_text().splitlines()
    assert len(uploads) == 4
    archive_dir = uploads[0].removesuffix("/manifest.json")
    assert uploads == [
        f"{archive_dir}/manifest.json",
        f"{archive_dir}/goldens.zip",
        f"{REPO}/{SUBPATH}/{profile}/latest/manifest.json",
        f"{REPO}/{SUBPATH}/{profile}/latest/goldens.zip",
    ]

    archive_manifest = fake_store / f"{archive_dir}/manifest.json"
    archive_zip = fake_store / f"{archive_dir}/goldens.zip"
    latest_manifest = fake_store / f"{REPO}/{SUBPATH}/{profile}/latest/manifest.json"
    latest_zip = fake_store / f"{REPO}/{SUBPATH}/{profile}/latest/goldens.zip"
    assert archive_manifest.read_bytes() == latest_manifest.read_bytes()
    assert archive_zip.read_bytes() == latest_zip.read_bytes()

    with zipfile.ZipFile(latest_zip) as archive:
        assert archive.read("manifest.json") == latest_manifest.read_bytes()
        assert set(archive.namelist()) == {
            "manifest.json",
            "snapshot/builder/opbuilder/clip/Case.json",
            "snapshot/builder/opbuilder/inverse_op/Case.json",
            "session_snapshot/builder/opbuilder/inverse_op/Case.json",
            "snapshot/builder/opbuilder/tile/Case.json",
        }
    manifest = json.loads(latest_manifest.read_text())
    assert manifest["golden_profile"] == profile
    assert manifest["passing_groups"] == ["Clip", "Inverse", "Tile"]
    assert manifest["golden_count"] == 4


def test_publish_supports_windows_binary_and_build_root_cache(tmp_path: Path) -> None:
    qairt_root = tmp_path / "qairt"
    qairt_root.mkdir()
    (qairt_root / "sdk.yaml").write_text(f"version: {QAIRT_VERSION}\n")

    build_dir = tmp_path / "windows-x86_64-internal-symbols"
    bin_dir = build_dir / "Release"
    bin_dir.mkdir(parents=True)
    provider_test = bin_dir / "onnxruntime_provider_test.exe"
    provider_test.touch()
    provider_test.chmod(provider_test.stat().st_mode | stat.S_IXUSR)
    (build_dir / "CMakeCache.txt").write_text(f"onnxruntime_QNN_HOME:PATH={qairt_root}\n")
    ort_source = build_dir / "_deps" / "ort_core-src"
    ort_source.mkdir(parents=True)
    (ort_source / "VERSION_NUMBER").write_text(f"{ORT_VERSION}\n")

    results_dir = bin_dir / "snapshot_accuracy_results"
    results_dir.mkdir()
    (results_dir / "accuracy_results.json").write_text(
        json.dumps(
            {
                "testsuites": [
                    {
                        "name": "QnnAcc_Clip_AccuracyTest",
                        "testsuite": [{"result": "COMPLETED", "status": "RUN", "failures": []}],
                    }
                ]
            }
        )
    )
    golden_dir = tmp_path / "goldens"
    golden_file = golden_dir / "snapshot/builder/opbuilder/clip/Case.json"
    golden_file.parent.mkdir(parents=True)
    golden_file.write_text("{}")

    env = os.environ.copy()
    env["PYTHON_BIN"] = sys.executable
    result = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            f"--build-dir={build_dir}",
            f"--golden-dir={golden_dir}",
            "--golden-profile=windows-x86_64-htp-simulator",
            "--skip-regen",
            "--dry-run",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode == 0, result.stderr
    assert f"profile=windows-x86_64-htp-simulator qairt={QAIRT_VERSION} ort={ORT_VERSION}" in result.stderr
