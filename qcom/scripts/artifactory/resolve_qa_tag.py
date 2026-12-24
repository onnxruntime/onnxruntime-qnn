# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import os
from datetime import date
from pathlib import Path

from artifactory import valid_artifact_name


def main() -> None:
    tag = os.environ.get("REQUESTED_QA_TAG")
    if not tag:
        tag = f"nightly-{date.today().isoformat()}-{os.environ['GITHUB_SHA'][:10]}"
    try:
        tag = valid_artifact_name(tag)
    except ValueError:
        raise SystemExit(
            "Invalid qa_tag: start with a letter and use only letters, digits, dots, underscores, or hyphens."
        ) from None

    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        output.write(f"qa_tag={tag}\n")


if __name__ == "__main__":
    main()
