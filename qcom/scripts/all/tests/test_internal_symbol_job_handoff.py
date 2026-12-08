# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import tarfile
from pathlib import Path

import yaml
from archive_tests import archive_linux

REPO = Path(__file__).resolve().parents[4]


def test_linux_validation_has_archive_dependency_and_post_test_cleanup():
    workflow = yaml.safe_load((REPO / ".github/workflows/qualcomm-internal-build-and-test-single-os.yml").read_text())
    build = workflow["jobs"]["build"]
    test = workflow["jobs"]["test"]
    assert test["needs"] == ["build"]
    assert "inputs.target_os == 'linux' && inputs.qnn_internal_test_symbols" in test["if"]
    build_ids = {s.get("id") for s in build["steps"]}
    assert "linux_snapshot_routing" not in build_ids
    test_ids = {s.get("id") for s in test["steps"]}
    assert {"platform_validation", "linux_snapshot_routing"} <= test_ids
    names = [s.get("name", "") for s in test["steps"]]
    assert names.index("Download Linux internal-symbol test inputs") < names.index(
        "Extract Linux internal-symbol test inputs"
    )
    assert names.index("Extract Linux internal-symbol test inputs") < names.index(
        "Prepare aligned goldens for Linux snapshot routing"
    )
    assert names.index("Upload Test Results") < names.index("Clean Linux internal-symbol test outputs")
    action = next(s for s in build["steps"] if s.get("uses") == "./.github/actions/internal-symbol-test-inputs")
    assert build["steps"].index(action) > next(
        i for i, s in enumerate(build["steps"]) if s.get("name") == "Upload Wheel to Artifactory"
    )
    assert "job.status == 'success'" in action["with"]["publish"]
    assert next(s for s in test["steps"] if s.get("name") == "Upload Test Results")["with"]["overwrite"] is True
    assert (
        "!(inputs.target_os == 'linux' && inputs.qnn_internal_test_symbols)"
        in next(s for s in build["steps"] if s.get("id") == "platform_validation")["if"]
    )


def test_pack_upload_cleanup_order_and_rerun_retention():
    action = yaml.safe_load((REPO / ".github/actions/internal-symbol-test-inputs/action.yml").read_text())
    steps = action["runs"]["steps"]
    assert [s["name"] for s in steps] == [
        "Pack Windows ARM64 internal-symbol test inputs",
        "Upload internal-symbol test inputs",
        "Clean Linux producer outputs",
    ]
    assert steps[1]["with"]["retention-days"] == 7
    assert "always()" in steps[2]["if"]
    assert steps[2]["continue-on-error"]


def test_linux_archive_carries_configured_version_evidence(tmp_path):
    target = "linux-x86_64_ubuntu_22_04-internal-symbols"
    release = tmp_path / "build" / target / "Release"
    version = release / "_deps/ort_core-src/VERSION_NUMBER"
    version.parent.mkdir(parents=True)
    version.write_text("1.30.0\n")
    (release / "CMakeCache.txt").write_text("onnxruntime_QNN_HOME:PATH=/container/sdk\n")
    (release / "qairt-sdk.yaml").write_text("version: 2.53.0\n")
    (release / "unrelated.txt").write_text("omit")
    archive_linux(target, repo_root=tmp_path)
    with tarfile.open(tmp_path / "build" / f"onnxruntime-tests-{target}.tar.bz2") as archive:
        for item in (version, release / "CMakeCache.txt", release / "qairt-sdk.yaml"):
            assert archive.extractfile(str(item.relative_to(tmp_path))).read() == item.read_bytes()
        assert str((release / "unrelated.txt").relative_to(tmp_path)) not in archive.getnames()
