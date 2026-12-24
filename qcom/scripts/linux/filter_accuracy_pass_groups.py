#!/usr/bin/env python3
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Compatibility entry point for filter_passing_routing_groups.py."""

import importlib.util
import sys
from pathlib import Path

_script = Path(__file__).resolve().with_name("filter_passing_routing_groups.py")
sys.path.insert(0, str(_script.parent))
_spec = importlib.util.spec_from_file_location("filter_passing_routing_groups_compat", _script)
if _spec is None or _spec.loader is None:
    raise ImportError(f"Cannot load {_script}")
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
globals().update({name: value for name, value in vars(_impl).items() if not name.startswith("_")})

if __name__ == "__main__":
    raise SystemExit(_impl.main())
