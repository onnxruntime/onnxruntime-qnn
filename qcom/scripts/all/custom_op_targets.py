# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Read the architecture policy shared by CustomOp builders and host tooling."""

import json
from pathlib import Path


def supported_custom_op_arches() -> tuple[int, ...]:
    targets = json.loads(Path(__file__).with_suffix(".json").read_text())
    return tuple(int(arch) for arch in targets)
