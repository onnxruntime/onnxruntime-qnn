#!/usr/bin/env python3
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Record uncompressed Release QNN EP binary sizes from ZIP/TGZ packages as JSON."""

import argparse
import json
import os
import tarfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

PLATFORMS = {
    "windows-arm64": "*-win-arm64.zip",
    "windows-arm64ec": "*-win-arm64ec.zip",
    "windows-arm64x": "*-win-arm64x.zip",
    "windows-x86_64": "*-win-x64.zip",
    # Linux archives can share an x64 filename; the build directory identifies the platform.
    "linux-aarch64_manylinux_2_34": "*-linux-*.tgz",
    "linux-x86_64_ubuntu_22_04": "*-linux-*.tgz",
}


def collect_sizes(build_dir: Path) -> list[dict]:
    rows = []
    for platform, suffix in PLATFORMS.items():
        archives = sorted((build_dir / platform / "Release").rglob(f"onnxruntime-qnn-{suffix}"))
        if len(archives) != 1:
            raise ValueError(f"{platform}: expected one Release archive, found {len(archives)}: {archives}")
        archive = archives[0]
        library = "onnxruntime_providers_qnn.dll" if archive.suffix == ".zip" else "libonnxruntime_providers_qnn.so"
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as package:
                sizes = [
                    entry.file_size
                    for entry in package.infolist()
                    if not entry.is_dir() and PurePosixPath(entry.filename).name == library
                ]
        else:
            with tarfile.open(archive, "r:gz") as package:
                sizes = [
                    entry.size for entry in package if entry.isfile() and PurePosixPath(entry.name).name == library
                ]
        if len(sizes) != 1 or sizes[0] <= 0:
            raise ValueError(f"{archive}: expected one nonempty {library}, found sizes {sizes}")
        rows.append({"platform": platform, "archive": archive.name, "library": library, "size_bytes": sizes[0]})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument("--qa-tag", required=True)
    args = parser.parse_args()

    generated_at = datetime.now(timezone.utc)
    report = {
        "qa_tag": args.qa_tag,
        "date": generated_at.date().isoformat(),
        "generated_at": generated_at.isoformat(),
        "commit_sha": os.environ.get("GITHUB_SHA", "local"),
        "ref": os.environ.get("GITHUB_REF", "local"),
        "ep_version": (Path(__file__).resolve().parents[3] / "VERSION_NUMBER").read_text().strip(),
        "sizes": collect_sizes(args.build_dir),
    }
    output = args.build_dir / "qnn-ep-sizes.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Recorded QNN EP binary sizes: {output}")


if __name__ == "__main__":
    main()
