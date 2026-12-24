#!/usr/bin/env python3
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from artifactory import QaArtifactory, initialize_logging, valid_artifact_name
from publish_qa import REPO_ROOT

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "all"))
from qairt_sdk_identity import sdk_manifest_identity


def read_qairt_metadata(results_dir: Path) -> dict:
    unavailable = {"qairt_version": None, "qairt_sdk_identity": None}
    # Multi-config Windows puts binaries one level below the configured build.
    for directory in (results_dir, results_dir.parent):
        manifest = directory / "qairt-sdk.yaml"
        try:
            content = manifest.read_bytes()
        except FileNotFoundError:
            continue
        except OSError:
            logging.warning("Could not read the configured QAIRT SDK manifest.")
            return unavailable
        if not content:
            logging.warning("The configured QAIRT SDK manifest is empty.")
            return unavailable
        try:
            version = re.search(r"(?mi)^[ \t]*version[ \t]*:[ \t]*([^\r\n]*)", content.decode("utf-8-sig"))
        except UnicodeDecodeError:
            version = None
        value = version[1].strip().strip("\"'") if version else ""
        if not value:
            logging.warning("The configured QAIRT SDK manifest has no readable version.")
        return {
            "qairt_version": value or None,
            "qairt_sdk_identity": sdk_manifest_identity(content),
        }
    logging.warning("No configured QAIRT SDK manifest is available; publishing results without SDK metadata.")
    return unavailable


def prepare_results(results_dir: Path, output: Path, metadata: dict) -> None:
    reports = sorted(path for path in results_dir.glob("*.results.xml") if path.is_file())
    logs = sorted(path for path in (results_dir / "Testing" / "Temporary").glob("*.log") if path.is_file())
    metadata = {**metadata, **read_qairt_metadata(results_dir), "junit_reports": [path.name for path in reports]}
    if not reports:
        logging.warning("No JUnit reports were produced; publishing metadata and available CTest logs.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("metadata.json", json.dumps(metadata, indent=2) + "\n")
        for path in reports + logs:
            archive.write(path, path.relative_to(results_dir).as_posix())


def main() -> None:
    initialize_logging("publish_test_results.py")
    parser = argparse.ArgumentParser(
        description="Bundle nightly production test results and publish them to QA Artifactory."
    )
    parser.add_argument(
        "--qa-tag",
        type=valid_artifact_name,
        default=os.environ.get("QNN_QA_TAG"),
        help="QA tag (defaults to QNN_QA_TAG)",
    )
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--target-os", required=True)
    parser.add_argument("--target-arch", required=True)
    parser.add_argument("--build-config", required=True)
    parser.add_argument("--target-py-version", required=True)
    parser.add_argument("--test-outcome", choices=("success", "failure"), required=True)
    args = parser.parse_args()
    if args.qa_tag is None:
        parser.error("--qa-tag or QNN_QA_TAG is required")
    run_id = os.environ["GITHUB_RUN_ID"]
    run_attempt = os.environ["GITHUB_RUN_ATTEMPT"]
    name = valid_artifact_name(
        f"{args.target_os}-{args.target_arch}-{args.build_config}-py{args.target_py_version}"
        f"-test-results-{run_id}-attempt{run_attempt}"
    )
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "qa_tag": args.qa_tag,
        "commit": os.environ["GITHUB_SHA"],
        "ref": os.environ["GITHUB_REF"],
        "run_id": run_id,
        "run_attempt": run_attempt,
        "run_url": f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{run_id}/attempts/{run_attempt}",
        "target_os": args.target_os,
        "target_arch": args.target_arch,
        "build_config": args.build_config,
        "target_py_version": args.target_py_version,
        "test_step_outcome": args.test_outcome,
        "run_qnn_accuracy": os.environ.get("QNN_UT_RUN_ACCURACY", "0") == "1"
        or args.target_arch == "aarch64_manylinux_2_34",
    }
    output = REPO_ROOT / "build" / "nightly-test-results" / f"{name}.zip"
    prepare_results(args.results_dir, output, metadata)
    # Make this run's completed bundle available even if the remote upload fails.
    if github_output := os.environ.get("GITHUB_OUTPUT"):
        with Path(github_output).open("a", encoding="utf-8") as stream:
            stream.write(f"bundle_name={name}\nbundle_path={output}\n")

    if not os.environ.get("BUILD_ARTIFACTORY_REPO"):
        print("::warning::Artifactory is not configured for nightly test results.")
        return
    client = QaArtifactory(args.qa_tag)
    destination = f"{client.artifact_root}/test-results/{name}/"
    logging.info("Publishing test results to %s", destination)
    try:
        client.upload(output.parent, output.name, destination)
    except (OSError, subprocess.CalledProcessError):
        print(
            "::warning::Nightly test results could not be uploaded to Artifactory. The ZIP is available for GitHub Actions upload.",
            flush=True,
        )
        raise


if __name__ == "__main__":
    main()
