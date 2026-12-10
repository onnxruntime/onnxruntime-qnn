# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Read the architecture policy shared by CustomOp builders and host tooling."""

import json
from pathlib import Path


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


def supported_custom_op_arches() -> tuple[int, ...]:
    targets = read_targets(Path(__file__).with_suffix(".json"))
    return tuple(int(arch) for arch in targets)
