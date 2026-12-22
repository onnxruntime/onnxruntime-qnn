# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Snapshot routing entry point; the legacy source owner preserves validator hashes."""

import importlib.util
import sys
from pathlib import Path

_script = Path(__file__).resolve().with_name("export_accuracy_routing.py")
sys.path.insert(0, str(_script.parent))
_spec = importlib.util.spec_from_file_location("snapshot_routing_source", _script)
if _spec is None or _spec.loader is None:
    raise ImportError(f"Cannot load {_script}")
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
globals().update({name: value for name, value in vars(_impl).items() if not name.startswith("_")})

if __name__ == "__main__":
    raise SystemExit(_impl.main())
