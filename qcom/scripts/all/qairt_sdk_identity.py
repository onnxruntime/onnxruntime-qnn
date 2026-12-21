# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Record QAIRT build identity without embedding the SDK's mount path."""

import argparse
import hashlib
import json
from pathlib import Path


def sdk_identity(sdk: Path) -> dict[str, str]:
    manifest = sdk / "sdk.yaml"
    if not manifest.is_file() or not manifest.stat().st_size:
        raise ValueError(f"Missing QAIRT build manifest: {manifest}")
    # sdk.yaml includes the SDK version and build_id; directory names and Docker
    # mount paths do not identify a release build.
    return {"schema": "qairt-sdk-manifest-v1", "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}


def require_build_sdk(build: Path, sdk: Path) -> dict[str, str]:
    stamp = build.parent / f"qairt-sdk-identity-{build.name}.json"
    if not stamp.is_file():
        raise ValueError(f"Rebuild to record the QAIRT SDK build identity: {build}")
    identity = sdk_identity(sdk)
    if json.loads(stamp.read_text()) != identity:
        raise ValueError("Build and archive must use the same QAIRT SDK build identity")
    return identity


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path)
    action.add_argument("--check-build", type=Path)
    args = parser.parse_args()
    if args.check_build is not None:
        require_build_sdk(args.check_build, args.sdk)
    else:
        args.output.write_text(json.dumps(sdk_identity(args.sdk), indent=2) + "\n")
