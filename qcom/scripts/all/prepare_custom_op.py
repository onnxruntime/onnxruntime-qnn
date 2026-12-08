#!/usr/bin/env python3
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Package built CustomOp libraries and metadata without executing tests."""

import argparse
import json
import shutil
import struct
import tempfile
from pathlib import Path

from qairt_sdk_identity import require_build_sdk


def read_targets(path: Path) -> dict:
    targets = json.loads(path.read_text())
    if not targets:
        raise ValueError("No Custom Op targets")
    for arch, target in targets.items():
        if (
            set(target) != {"htp_arch", "soc_model", "vtcm_mb"}
            or arch != str(target["htp_arch"])
            or any(not isinstance(value, int) or value <= 0 for value in target.values())
        ):
            raise ValueError(f"Invalid Custom Op target: {arch}: {target}")
    return targets


def require_file(path: Path, machine: int | None = None) -> None:
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing or empty Custom Op artifact: {path}")
    if machine is not None:
        with path.open("rb") as stream:
            header = stream.read(20)
        if (
            len(header) < 20
            or header[:4] != b"\x7fELF"
            or header[5] != 1
            or struct.unpack_from("<H", header, 18)[0] != machine
        ):
            raise ValueError(f"Unexpected Custom Op artifact architecture: {path}")


def write_metadata(destination: Path, targets_file: Path, identity: dict[str, str]) -> None:
    for name in ("run_custom_op_tests.sh", "README.md"):
        shutil.copy2(Path(__file__).parent / "custom_op" / name, destination / name)
    shutil.copy2(targets_file, destination / "targets.json")
    (destination / "sdk-version.txt").unlink(missing_ok=True)
    (destination / "sdk-identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    targets = read_targets(targets_file)
    metadata = destination / "targets"
    if metadata.exists():
        shutil.rmtree(metadata)
    metadata.mkdir()
    for arch, target in targets.items():
        (metadata / f"{arch}.txt").write_text(
            ":".join(str(target[key]) for key in ("htp_arch", "soc_model", "vtcm_mb")) + "\n"
        )


def prepare(build: Path, targets_file: Path, qairt_sdk: Path) -> None:
    build = build.resolve()
    identity = require_build_sdk(build, qairt_sdk)
    destination = build / "custom_op"
    targets = read_targets(targets_file)
    libraries = [destination / "op_packages/htp/libQnnMyAddOpPackage.so"]
    libraries.extend(destination / f"op_packages/htp/hexagon-v{arch}/libQnnMyAddOpPackage.so" for arch in targets)
    for library in libraries:
        require_file(library)
    # Contexts are test outputs; archives contain only the built assets.
    if (destination / "contexts").exists():
        shutil.rmtree(destination / "contexts")
    write_metadata(destination, targets_file, identity)


def prepare_arm64(producer: Path, destination: Path, sdk: Path, runtime_abi: str = "aarch64-oe-linux-gcc11.2") -> None:
    producer, destination, sdk = (path.resolve() for path in (producer, destination, sdk))
    identity = require_build_sdk(destination.parent, sdk)
    if json.loads((producer / "sdk-identity.json").read_text()) != identity:
        raise ValueError("The Custom Op producer and Linux ARM64 runtime must use the same QAIRT SDK")
    if runtime_abi not in ("aarch64-oe-linux-gcc11.2", "aarch64-ubuntu-gcc9.4"):
        raise ValueError(f"Unsupported Linux ARM64 runtime ABI: {runtime_abi}")
    targets = read_targets(producer / "targets.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="custom-op-linux-arm64-", dir=destination.parent) as temporary:
        stage = Path(temporary)
        runtime = stage / "runtime"
        runtime.mkdir()
        for name in ("libQnnHtp.so", "libQnnSystem.so"):
            source = sdk / "lib" / runtime_abi / name
            require_file(source, 183)
            shutil.copy2(source, runtime / name)
        for arch in targets:
            skel = producer / "op_packages/htp" / f"hexagon-v{arch}" / "libQnnMyAddOpPackage.so"
            require_file(skel, 164)
            package = stage / "op_packages/htp" / f"hexagon-v{arch}"
            package.mkdir(parents=True)
            shutil.copy2(skel, package / skel.name)
            stub = sdk / "lib" / runtime_abi / f"libQnnHtpV{arch}Stub.so"
            backend_skel = sdk / "lib" / f"hexagon-v{arch}" / "unsigned" / f"libQnnHtpV{arch}Skel.so"
            require_file(stub, 183)
            require_file(backend_skel, 164)
            for source in (stub, backend_skel):
                shutil.copy2(source, runtime / source.name)
        write_metadata(stage, producer / "targets.json", identity)
        if destination.exists():
            shutil.rmtree(destination)
        shutil.move(str(stage), destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--qairt-sdk", type=Path, required=True)
    parser.add_argument("--producer-package", type=Path, help="Stage Linux ARM64 assets from an x86 package")
    parser.add_argument("--runtime-abi", default="aarch64-oe-linux-gcc11.2")
    parser.add_argument("--targets", type=Path, default=Path(__file__).with_name("custom_op_targets.json"))
    args = parser.parse_args()
    if args.producer_package:
        prepare_arm64(args.producer_package, args.build / "custom_op", args.qairt_sdk, args.runtime_abi)
    else:
        prepare(args.build, args.targets, args.qairt_sdk)


if __name__ == "__main__":
    main()
