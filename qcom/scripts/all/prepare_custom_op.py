#!/usr/bin/env python3
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Package built CustomOp libraries and metadata without executing tests."""

import argparse
import json
import shutil
from pathlib import Path

from qairt_sdk_identity import require_build_sdk


def write_metadata(destination: Path, targets_file: Path, qairt_sdk: Path, identity: dict[str, str]) -> None:
    for name in ("run_custom_op_tests.sh", "README.md"):
        shutil.copy2(Path(__file__).parent / "custom_op" / name, destination / name)
    shutil.copy2(targets_file, destination / "targets.json")
    (destination / "sdk-version.txt").write_text(qairt_sdk.name + "\n")
    (destination / "sdk-identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    targets = json.loads(targets_file.read_text())
    metadata = destination / "targets"
    if metadata.exists():
        shutil.rmtree(metadata)
    metadata.mkdir()
    for arch, target in targets.items():
        if arch != str(target["htp_arch"]) or any(
            not isinstance(value, int) or value <= 0 for value in target.values()
        ):
            raise ValueError(f"Invalid target: {arch}: {target}")
        (metadata / f"{arch}.txt").write_text(
            ":".join(str(target[key]) for key in ("htp_arch", "soc_model", "vtcm_mb")) + "\n"
        )


def prepare(build: Path, targets_file: Path, qairt_sdk: Path) -> None:
    build = build.resolve()
    identity = require_build_sdk(build, qairt_sdk)
    destination = build / "custom_op"
    targets = json.loads(targets_file.read_text())
    libraries = [destination / "op_packages/htp/libQnnMyAddOpPackage.so"]
    libraries.extend(destination / f"op_packages/htp/hexagon-v{arch}/libQnnMyAddOpPackage.so" for arch in targets)
    for library in libraries:
        if not library.is_file() or not library.stat().st_size:
            raise ValueError(f"Missing Custom Op package: {library}")
    # Contexts are test outputs; archives contain only the built assets.
    if (destination / "contexts").exists():
        shutil.rmtree(destination / "contexts")
    write_metadata(destination, targets_file, qairt_sdk, identity)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--qairt-sdk", type=Path, required=True)
    parser.add_argument("--targets", type=Path, default=Path(__file__).with_name("custom_op_targets.json"))
    args = parser.parse_args()
    prepare(args.build, args.targets, args.qairt_sdk)


if __name__ == "__main__":
    main()
