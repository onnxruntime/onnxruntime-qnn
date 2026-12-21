# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""pytest configuration: make qcom/scripts/linux importable from this sub-directory."""

import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


# Linux x86_64-only tests; skip collection elsewhere.
if not (sys.platform.startswith("linux") and platform.machine() in ("x86_64", "AMD64")):
    collect_ignore_glob = ["*"]
