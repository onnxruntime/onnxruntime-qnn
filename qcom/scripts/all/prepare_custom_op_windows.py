#!/usr/bin/env python3
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Stage the opt-in Windows ARM64 Custom Op spike from a same-SDK Linux producer."""

import argparse
import hashlib
import json
import shutil
import struct
import tempfile
from pathlib import Path

TARGETS = json.loads(Path(__file__).with_name("custom_op_windows_targets.json").read_text())


def require_file(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty spike artifact: {path}")


def prepare(linux_build: Path, windows_build: Path, sdk: Path) -> Path:
    linux_build, windows_build, sdk = (path.resolve() for path in (linux_build, windows_build, sdk))
    package = linux_build / "custom_op"
    if (package / "sdk-version.txt").read_text().strip() != sdk.name:
        raise ValueError("Linux contexts and Windows runtime must use the same QAIRT SDK")
    windows_profile = package / "windows"
    for name in ("sdk-version.txt", "targets.json"):
        require_file(windows_profile / name)
    if (windows_profile / "sdk-version.txt").read_text().strip() != sdk.name:
        raise ValueError("Windows contexts and runtime must use the same QAIRT SDK")
    if json.loads((windows_profile / "targets.json").read_text()) != TARGETS:
        raise ValueError("Windows producer targets must match the Windows target profiles")
    for build in (linux_build, windows_build):
        # VS multi-config binaries may have one extra Release/Debug directory.
        stamp = build.parent / f"qairt-sdk-path-{build.name}.txt"
        if not stamp.is_file():
            stamp = build.parent.parent / f"qairt-sdk-path-{build.parent.name}.txt"
        if not stamp.is_file():
            raise ValueError(f"Build must use the context producer's QAIRT SDK: {build}")
        data = stamp.read_bytes()
        sdk_path = data.decode("utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig").strip()
        if sdk_path.replace("\\", "/").rstrip("/").split("/")[-1] != sdk.name:
            raise ValueError(f"Build must use the context producer's QAIRT SDK: {build}")
    executable = windows_build / "onnxruntime_provider_test.exe"
    require_file(executable)
    data = executable.read_bytes()
    if len(data) < 64 or data[:2] != b"MZ":
        raise ValueError("The spike requires a native Windows ARM64 provider test executable")
    pe = struct.unpack_from("<I", data, 60)[0]
    if pe + 6 > len(data) or data[pe : pe + 4] != b"PE\0\0" or struct.unpack_from("<H", data, pe + 4)[0] != 0xAA64:
        raise ValueError("The spike requires native ARM64; x64 and ARM64EC/X are unsupported")
    runtime = sdk / "lib/aarch64-windows-msvc"
    required_runtime = ["QnnHtp.dll", "QnnSystem.dll"]
    for arch in TARGETS:
        required_runtime += [f"QnnHtpV{arch}Stub.dll"]
    for name in required_runtime:
        require_file(runtime / name)
    destination = windows_build / "custom_op"
    with tempfile.TemporaryDirectory(prefix="custom-op-wos-", dir=windows_build) as temporary:
        stage = Path(temporary)
        for arch, target in TARGETS.items():
            context = windows_profile / "contexts" / arch
            if json.loads((context / "target.json").read_text()) != target:
                raise ValueError(f"Unexpected WoS spike target V{arch}")
            if (context / "target.txt").read_text().strip() != ":".join(
                str(target[k]) for k in ("htp_arch", "soc_model", "vtcm_mb")
            ):
                raise ValueError(f"Inconsistent WoS target metadata V{arch}")
            require_file(context / "myadd_ctx.onnx")
            require_file(context / "myadd_qdq.onnx")
            binaries = list(context.glob("*.bin"))
            if not binaries:
                raise ValueError(f"Missing external context binary V{arch}")
            for binary in binaries:
                require_file(binary)
            shutil.copytree(context, stage / "contexts" / arch)
            skel = package / "op_packages/htp" / f"hexagon-v{arch}" / "libQnnMyAddOpPackage.so"
            require_file(skel)
            # Hexagon ELF e_machine = 164; reject accidental host-library hand-offs.
            header = skel.read_bytes()[:20]
            if (
                len(header) < 20
                or header[:4] != b"\x7fELF"
                or header[5] != 1
                or struct.unpack_from("<H", header, 18)[0] != 164
            ):
                raise ValueError(f"Expected a Hexagon DSP package: {skel}")
            dsp_dir = stage / "op_packages/htp" / f"hexagon-v{arch}"
            dsp_dir.mkdir(parents=True)
            shutil.copy2(skel, dsp_dir / skel.name)
            runtime_dir = stage / "runtime" / arch
            runtime_dir.mkdir(parents=True)
            for name in ("QnnHtp.dll", "QnnSystem.dll", f"QnnHtpV{arch}Stub.dll"):
                shutil.copy2(runtime / name, runtime_dir / name)
            for name in (f"libQnnHtpV{arch}Skel.so", f"libqnnhtpv{arch}.cat"):
                runtime_file = sdk / "lib" / f"hexagon-v{arch}" / "unsigned" / name
                require_file(runtime_file)
                shutil.copy2(runtime_file, runtime_dir / runtime_file.name)
        assets = Path(__file__).parent / "custom_op"
        for name in ("run_custom_op_tests.ps1", "README.md"):
            shutil.copy2(assets / name, stage / name)
        (stage / "sdk-version.txt").write_text(sdk.name + "\n")
        hashes = {
            path.relative_to(stage).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(stage.rglob("*"))
            if path.is_file()
        }
        (stage / "spike-inputs.json").write_text(
            json.dumps({"sdk_version": sdk.name, "targets": TARGETS, "sha256": hashes}, indent=2) + "\n"
        )
        if destination.exists():
            shutil.rmtree(destination)
        shutil.move(str(stage), destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--linux-build", type=Path, required=True)
    parser.add_argument("--windows-build", type=Path, required=True)
    parser.add_argument("--qairt-sdk", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.linux_build, args.windows_build, args.qairt_sdk))


if __name__ == "__main__":
    main()
