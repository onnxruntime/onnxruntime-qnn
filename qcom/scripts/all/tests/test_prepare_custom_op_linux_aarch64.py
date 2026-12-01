# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import json
import struct

import pytest
from prepare_custom_op_linux_aarch64 import prepare


def elf(path, machine):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = bytearray(20)
    header[:4] = b"\x7fELF"
    header[5] = 1
    struct.pack_into("<H", header, 18, machine)
    path.write_bytes(header)


@pytest.fixture
def fixture(tmp_path):
    producer = tmp_path / "producer"
    context = producer / "contexts/73"
    context.mkdir(parents=True)
    target = {"htp_arch": 73, "soc_model": 60, "vtcm_mb": 8}
    (producer / "targets.json").write_text(json.dumps({"73": target}))
    (context / "target.json").write_text(json.dumps(target))
    (context / "target.txt").write_text("73:60:8")
    for name in ("myadd_ctx.onnx", "myadd_qdq.onnx", "myadd.bin"):
        (context / name).write_text("fixture")
    for name in ("README.md", "run_custom_op_tests.sh"):
        (producer / name).write_text("fixture")
    sdk = tmp_path / "sdk/2.52"
    (producer / "sdk-version.txt").write_text(sdk.name)
    for name in ("libQnnHtp.so", "libQnnSystem.so", "libQnnHtpV73Stub.so"):
        elf(sdk / "lib/aarch64-oe-linux-gcc11.2" / name, 183)
    elf(sdk / "lib/hexagon-v73/unsigned/libQnnHtpV73Skel.so", 164)
    elf(producer / "op_packages/htp/hexagon-v73/libQnnMyAddOpPackage.so", 164)
    destination = tmp_path / "build/linux-aarch64/Release/custom_op"
    destination.mkdir(parents=True)
    (destination / "previous").write_text("previous")
    (destination.parent.parent / "qairt-sdk-path-Release.txt").write_text(str(sdk))
    return producer, destination, sdk


def test_stages_only_consumer_artifacts(fixture):
    producer, destination, sdk = fixture
    prepare(producer, destination, sdk)
    assert (destination / "contexts/73/myadd.bin").is_file()
    assert len(list((destination / "runtime").iterdir())) == 4
    assert not (destination / "op_packages/htp/linux-x86_64").exists()
    assert not (destination / "previous").exists()


@pytest.mark.parametrize("failure", ["sdk", "bin", "skel", "machine", "target"])
def test_invalid_producer_preserves_destination(fixture, failure):
    producer, destination, sdk = fixture
    if failure == "sdk":
        (producer / "sdk-version.txt").write_text("different")
    elif failure == "bin":
        (producer / "contexts/73/myadd.bin").unlink()
    elif failure == "skel":
        (sdk / "lib/hexagon-v73/unsigned/libQnnHtpV73Skel.so").unlink()
    elif failure == "machine":
        elf(sdk / "lib/aarch64-oe-linux-gcc11.2/libQnnHtp.so", 62)
    else:
        (producer / "contexts/73/target.txt").write_text("73:87:8")
    with pytest.raises(ValueError):
        prepare(producer, destination, sdk)
    assert (destination / "previous").read_text() == "previous"
