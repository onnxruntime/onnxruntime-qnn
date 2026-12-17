#!/usr/bin/env python3
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import argparse
import json
import logging
import os
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from artifactory import Artifactory, initialize_logging, valid_artifact_name
from publish_ci import REPO_ROOT


def prepare_results(results_dir: Path, output: Path, metadata: dict) -> None:
    reports = sorted(path for path in results_dir.glob("*.results.xml") if path.is_file())
    logs = sorted(path for path in (results_dir / "Testing" / "Temporary").glob("*.log") if path.is_file())
    metadata = {**metadata, "junit_reports": [path.name for path in reports]}
    if not reports:
        logging.warning("No JUnit reports were produced; publishing metadata and available CTest logs.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("metadata.json", json.dumps(metadata, indent=2) + "\n")
        for path in reports + logs:
            archive.write(path, path.relative_to(results_dir).as_posix())


def main() -> None:
    initialize_logging("publish_test_results.py")
    parser = argparse.ArgumentParser(description="Publish nightly production test evidence to CI Artifactory.")
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--target-os", required=True)
    parser.add_argument("--target-arch", required=True)
    parser.add_argument("--build-config", required=True)
    parser.add_argument("--target-py-version", required=True)
    parser.add_argument("--test-outcome", choices=("success", "failure"), required=True)
    args = parser.parse_args()
    run_id = os.environ["GITHUB_RUN_ID"]
    run_attempt = os.environ["GITHUB_RUN_ATTEMPT"]
    name = valid_artifact_name(
        f"{args.target_os}-{args.target_arch}-{args.build_config}-py{args.target_py_version}"
        f"-test-results-{run_id}-attempt{run_attempt}"
    )
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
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
    client = Artifactory()
    # The test-store archive policy preserves seven days of evidence; ordinary
    # CI artifacts are removed after one day.
    destination = (
        f"{client.repo_path}/ci/qnn-ep-test-store/nightly-production-results/archive/"
        f"{metadata['created_at'][:10]}-{metadata['commit'][:10]}/{name}/"
    )
    logging.info("Publishing test results to %s", destination)
    client.upload(output.parent, output.name, destination)


if __name__ == "__main__":
    main()
