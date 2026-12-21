# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import json
import struct
from pathlib import Path

import pytest
from custom_op.prepare_custom_op import prepare, prepare_arm64
from qairt_sdk_identity import sdk_identity

TARGETS = Path(__file__).parents[1] / "custom_op_targets.json"


def elf(path, machine):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = bytearray(20)
    header[:4] = b"\x7fELF"
    header[5] = 1
    struct.pack_into("<H", header, 18, machine)
    path.write_bytes(header)


@pytest.fixture
def assets(tmp_path):
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    (sdk / "sdk.yaml").write_text("version: 2.52.0\nbuild_id: 261104115025\n")
    builds = [tmp_path / f"build/{platform}/Release" for platform in ("linux-x86_64", "linux-aarch64")]
    for build in builds:
        build.mkdir(parents=True)
        (build.parent / "qairt-sdk-identity-Release.json").write_text(json.dumps(sdk_identity(sdk)))
    package = builds[0] / "custom_op"
    elf(package / "op_packages/htp/libQnnMyAddOpPackage.so", 62)
    for name in ("libQnnHtp.so", "libQnnSystem.so"):
        elf(sdk / "lib/aarch64-oe-linux-gcc11.2" / name, 183)
    for arch in json.loads(TARGETS.read_text()):
        elf(package / f"op_packages/htp/hexagon-v{arch}/libQnnMyAddOpPackage.so", 164)
        elf(sdk / f"lib/aarch64-oe-linux-gcc11.2/libQnnHtpV{arch}Stub.so", 183)
        elf(sdk / f"lib/hexagon-v{arch}/unsigned/libQnnHtpV{arch}Skel.so", 164)
    return builds[0], builds[1], sdk


@pytest.mark.parametrize(
    "arm64,failure",
    [(arm64, failure) for arm64 in (False, True) for failure in (None, "sdk", "package", "target")]
    + [(True, "runtime"), (True, "machine")],
)
def test_packaging_assets_and_rejecting_invalid_inputs(assets, arm64, failure):
    producer, consumer, sdk = assets
    if arm64:
        prepare(producer, TARGETS, sdk)
    build = consumer if arm64 else producer
    package = build / "custom_op"
    stale = package / "contexts/81/stale.bin"
    stale.parent.mkdir(parents=True)
    stale.write_text("previous output")
    targets = producer / "custom_op/targets.json" if arm64 else producer / "targets.json"
    if not arm64:
        targets.write_text(TARGETS.read_text())
    if failure == "sdk":
        (sdk / "sdk.yaml").write_text("different SDK")
    elif failure == "package":
        (producer / "custom_op/op_packages/htp/hexagon-v81/libQnnMyAddOpPackage.so").unlink()
    elif failure == "target":
        targets.write_text(json.dumps({"73": {"htp_arch": 81}}))
    elif failure in ("runtime", "machine"):
        runtime = sdk / "lib/aarch64-oe-linux-gcc11.2/libQnnHtp.so"
        if failure == "runtime":
            runtime.unlink()
        else:
            elf(runtime, 62)

    def package_assets():
        if arm64:
            prepare_arm64(producer / "custom_op", package, sdk)
        else:
            prepare(build, targets, sdk)

    if failure:
        with pytest.raises(ValueError):
            package_assets()
        assert stale.read_text() == "previous output"
        return
    # No provider executable or test invocation is needed for packaging.
    assert not (build / "onnxruntime_provider_test").exists()
    package_assets()
    assert not (package / "contexts").exists()
    assert (package / "run_custom_op_tests.sh").is_file()
    assert json.loads((package / "sdk-identity.json").read_text()) == sdk_identity(sdk)
    assert (package / "targets/81.txt").read_text().strip() == "81:87:8"
    assert (package / "op_packages/htp/libQnnMyAddOpPackage.so").exists() != arm64
    if arm64:
        assert len(list((package / "runtime").iterdir())) == 2 + 2 * len(json.loads(TARGETS.read_text()))


def test_arm64_rejects_producer_sdk_mismatch(assets):
    producer, consumer, sdk = assets
    prepare(producer, TARGETS, sdk)
    (producer / "custom_op/sdk-identity.json").write_text("{}")
    with pytest.raises(ValueError, match="same QAIRT SDK"):
        prepare_arm64(producer / "custom_op", consumer / "custom_op", sdk)


def test_windows_profile_packages_metadata_without_changing_native_targets(assets):
    producer, _, sdk = assets
    prepare(producer, TARGETS, sdk)
    package = producer / "custom_op"
    prepare(producer, TARGETS.with_name("custom_op_windows_targets.json"), sdk, "windows")
    assert (package / "targets/81.txt").read_text() == "81:87:8\n"
    assert (package / "windows/targets/81.txt").read_text() == "81:88:8\n"
    assert not (package / "windows/contexts").exists()
