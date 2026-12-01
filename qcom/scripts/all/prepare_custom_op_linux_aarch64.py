#!/usr/bin/env python3
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Stage Linux ARM64 AOT fixtures from a validated Linux x86_64 producer package."""

import argparse
import json
import shutil
import struct
import tempfile
from pathlib import Path


def require_file(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty Custom Op artifact: {path}")


def require_elf(path: Path, machine: int) -> None:
    require_file(path)
    with path.open("rb") as stream:
        header = stream.read(20)
    if (
        len(header) < 20
        or header[:4] != b"\x7fELF"
        or header[5] != 1
        or struct.unpack_from("<H", header, 18)[0] != machine
    ):
        raise ValueError(f"Unexpected Custom Op artifact architecture: {path}")


def prepare(producer: Path, destination: Path, sdk: Path, runtime_abi: str = "aarch64-oe-linux-gcc11.2") -> None:
    producer, destination, sdk = (path.resolve() for path in (producer, destination, sdk))
    if (producer / "sdk-version.txt").read_text().strip() != sdk.name:
        raise ValueError("The Custom Op producer and Linux ARM64 runtime must use the same QAIRT SDK")
    if runtime_abi not in ("aarch64-oe-linux-gcc11.2", "aarch64-ubuntu-gcc9.4"):
        raise ValueError(f"Unsupported Linux ARM64 runtime ABI: {runtime_abi}")
    stamp = destination.parent.parent / f"qairt-sdk-path-{destination.parent.name}.txt"
    if not stamp.is_file() or Path(stamp.read_text().strip()).resolve() != sdk:
        raise ValueError("The Linux ARM64 build and Custom Op runtime must use the same QAIRT SDK")
    targets = json.loads((producer / "targets.json").read_text())
    if not targets:
        raise ValueError("No Custom Op producer targets")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="custom-op-linux-arm64-", dir=destination.parent) as temporary:
        stage = Path(temporary)
        runtime = stage / "runtime"
        runtime.mkdir()
        for name in ("libQnnHtp.so", "libQnnSystem.so"):
            source = sdk / "lib" / runtime_abi / name
            require_elf(source, 183)
            shutil.copy2(source, runtime / name)
        for arch, target in targets.items():
            if arch != str(target["htp_arch"]) or any(
                not isinstance(value, int) or value <= 0 for value in target.values()
            ):
                raise ValueError(f"Invalid Custom Op producer target: {arch}")
            context = producer / "contexts" / arch
            if json.loads((context / "target.json").read_text()) != target or (
                context / "target.txt"
            ).read_text().strip() != ":".join(str(target[key]) for key in ("htp_arch", "soc_model", "vtcm_mb")):
                raise ValueError(f"Inconsistent Custom Op producer target: {arch}")
            for name in ("myadd_ctx.onnx", "myadd_qdq.onnx"):
                require_file(context / name)
            binaries = list(context.glob("*.bin"))
            if not binaries:
                raise ValueError(f"Missing external Custom Op context binary: {arch}")
            for binary in binaries:
                require_file(binary)
            shutil.copytree(context, stage / "contexts" / arch)
            skel = producer / "op_packages/htp" / f"hexagon-v{arch}" / "libQnnMyAddOpPackage.so"
            require_elf(skel, 164)
            package = stage / "op_packages/htp" / f"hexagon-v{arch}"
            package.mkdir(parents=True)
            shutil.copy2(skel, package / skel.name)
            stub = sdk / "lib" / runtime_abi / f"libQnnHtpV{arch}Stub.so"
            backend_skel = sdk / "lib" / f"hexagon-v{arch}" / "unsigned" / f"libQnnHtpV{arch}Skel.so"
            require_elf(stub, 183)
            require_elf(backend_skel, 164)
            for source in (stub, backend_skel):
                shutil.copy2(source, runtime / source.name)
        for name in ("targets.json", "sdk-version.txt", "run_custom_op_tests.sh", "README.md"):
            require_file(producer / name)
            shutil.copy2(producer / name, stage / name)
        if destination.exists():
            shutil.rmtree(destination)
        shutil.move(str(stage), destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--producer-package", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--qairt-sdk", type=Path, required=True)
    parser.add_argument("--runtime-abi", default="aarch64-oe-linux-gcc11.2")
    args = parser.parse_args()
    prepare(args.producer_package, args.destination, args.qairt_sdk, args.runtime_abi)


if __name__ == "__main__":
    main()
