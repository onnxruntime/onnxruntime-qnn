# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Export observed two-pass runner selection for future target consumers."""

# Keep the implementation at this path: migration validators fingerprint its bytes.
# New callers should use export_snapshot_routing.py.

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

SNAPSHOT_GROUP = re.compile(r"^QnnSnapshot_(.+?)_(?:OpBuilder|Session)(_\w+)?Test$")
GOLDEN_PROFILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def routing_candidates(suite: str, name: str) -> list[tuple[str, str, str | None, str]]:
    """Keep the instantiation prefix and enumerate every legal tier split."""
    prefix, _, base = suite.rpartition("/")
    tiers = {
        "QnnSnapshot_": ("OpBuilder", "Session"),
        "QnnAcc_": ("Accuracy",),
        "QnnInteg_": ("Integration",),
    }
    candidates = []
    for start, markers in tiers.items():
        if not base.startswith(start) or not base.endswith("Test"):
            continue
        body = base[len(start) : -len("Test")]
        for marker in markers:
            for match in re.finditer("_" + marker + r"(?=_|$)", body):
                group, variant = body[: match.start()], body[match.end() :]
                if re.fullmatch(r"\w+", group) and (not variant or re.fullmatch(r"_\w+", variant)):
                    candidates.append((prefix, group, variant or None, name))
    return candidates


def routing_identity(suite: str, name: str) -> tuple[str, str, str | None, str] | None:
    candidates = routing_candidates(suite, name)
    return candidates[0] if len(candidates) == 1 else None


def paired_graphs(graphs: list[tuple[str, str]], targets: list[tuple[str, str]]) -> dict[tuple[str, str], list[str]]:
    """An identity has one graph and one target; collisions never grant skips."""
    graph_ids: dict[tuple, list[str]] = {}
    target_ids: dict[tuple, list[tuple[str, str]]] = {}
    for suite, name in graphs:
        if not suite.split("/")[-1].startswith("QnnSnapshot_"):
            continue
        for identity in routing_candidates(suite, name):
            graph_ids.setdefault(identity, []).append(f"{suite}.{name}")
    for suite, name in targets:
        if not suite.split("/")[-1].startswith(("QnnAcc_", "QnnInteg_")):
            continue
        for identity in routing_candidates(suite, name):
            target_ids.setdefault(identity, []).append((suite, name))
    return {
        target: graph_ids[identity]
        for identity, partners in target_ids.items()
        if len(partners) == 1
        and len(graph_ids.get(identity, [])) == 1
        and routing_identity(*partners[0]) == identity
        and routing_identity(*graph_ids[identity][0].split(".", 1)) == identity
        for target in partners
    }


def partition_targets(graphs: list[tuple[str, str]], targets: list[tuple[str, str]]) -> tuple[list[str], list[str]]:
    """Unpaired Integration runs ordinarily; Accuracy stays in the routed pass."""
    pairs = paired_graphs(graphs, targets)
    ordinary, routed = [], []
    for suite, name in targets:
        destination = (
            ordinary if suite.split("/")[-1].startswith("QnnInteg_") and (suite, name) not in pairs else routed
        )
        destination.append(f"{suite}.{name}")
    return ordinary, routed


def parse_test_list(text: str) -> list[tuple[str, str]]:
    cases = []
    suite = ""
    for line in text.splitlines():
        name = line.split("#", 1)[0].strip()
        if not name:
            continue
        if not line[0].isspace():
            suite = name.removesuffix(".")
        elif suite and not any(part.startswith("DISABLED_") for part in (suite + "/" + name).split("/")):
            cases.append((suite, name))
    if len(cases) != len(set(cases)):
        raise ValueError("Duplicate test identity in test list")
    return sorted(cases)


def snapshot_status(case: dict) -> str:
    if case.get("errors") not in (None, [], 0):
        return "untrusted"
    failures = case.get("failures", [])
    if not isinstance(failures, list) or any(
        not isinstance(failure, dict) or not isinstance(failure.get("failure"), str) for failure in failures
    ):
        return "untrusted"
    if case.get("status") != "RUN" or case.get("result") != "COMPLETED":
        return "untrusted"
    messages = "\n".join(failure["failure"] for failure in failures)
    if "QNN_SNAPSHOT_DRIFT" in messages:
        return "drift"
    if "QNN_GOLDEN_ABSENT" in messages:
        return "untrusted"
    return "untrusted" if failures else "match"


def read_gtest_report(path: Path) -> dict:
    """Validate report health before its cases can authorize target skips."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("testsuites"), list):
        raise ValueError("Malformed GTest report")
    errors = data.get("errors", 0)
    if type(errors) is not int or errors != 0:
        raise ValueError("GTest report contains invalid or nonzero errors")
    for suite in data["testsuites"]:
        if not isinstance(suite, dict) or not isinstance(suite.get("testsuite", []), list):
            raise ValueError("Malformed GTest suite")
        errors = suite.get("errors", 0)
        if type(errors) is not int or errors != 0:
            raise ValueError("GTest suite contains errors")
        for case in suite.get("testsuite", []):
            if not isinstance(case, dict) or case.get("errors") not in (None, [], 0):
                raise ValueError("GTest testcase contains errors")
    return data


# Legacy Python consumers import this name.
read_snapshot_report = read_gtest_report


def load_snapshot_cases(path: Path) -> dict[tuple[str, str], str]:
    result = {}
    data = read_gtest_report(path)
    for suite in data["testsuites"]:
        for case in suite.get("testsuite", []):
            identity = (suite["name"], case["name"])
            if identity in result:
                raise ValueError("Duplicate Snapshot testcase identity")
            result[identity] = snapshot_status(case)
    return result


def read_manifest(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            return {}
        manifest = {}
        for key in ("qairt_version", "ort_version", "golden_profile"):
            field = value.get(key)
            valid = isinstance(field, str) and bool(field.strip())
            if key == "golden_profile":
                valid = valid and GOLDEN_PROFILE.fullmatch(field) is not None
            manifest[key] = field if valid else None
        return manifest
    except (OSError, ValueError):
        return {}


def export_result(args: argparse.Namespace) -> dict:
    snapshot_cases = parse_test_list(args.snapshot_list.read_text(encoding="utf-8"))
    target_list = getattr(args, "target_list", None) or args.accuracy_list
    target_cases = parse_test_list(target_list.read_text(encoding="utf-8"))
    if getattr(args, "integration_list", None) is not None:
        target_cases += parse_test_list(args.integration_list.read_text(encoding="utf-8"))
    if len(target_cases) != len(set(target_cases)):
        raise ValueError("Duplicate target identity")
    if not snapshot_cases or not target_cases:
        raise ValueError("Snapshot and target test universes must be nonempty")
    try:
        statuses = load_snapshot_cases(args.snapshot_json)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        statuses = {}
    # A nonzero process exit without any recorded failed case is incomplete
    # execution evidence, even if the report contains some passing cases.
    if args.snapshot_exit and not any(status != "match" for status in statuses.values()):
        statuses = {}

    manifest = read_manifest(args.manifest)
    versions_match = bool(
        args.qairt_version
        and args.ort_version
        and args.qairt_version == manifest.get("qairt_version")
        and args.ort_version == manifest.get("ort_version")
        and manifest.get("golden_profile")
    )
    snapshots = []
    for suite, name in snapshot_cases:
        if not suite.split("/")[-1].startswith("QnnSnapshot_"):
            raise ValueError(f"Unrecognized Snapshot suite: {suite}")
        record = {"test_id": f"{suite}.{name}", "status": statuses.get((suite, name), "untrusted")}
        snapshots.append(record)

    pairs = paired_graphs(snapshot_cases, target_cases)
    observations = {record["test_id"]: record for record in snapshots}

    decisions = []
    integration_decisions = []
    for suite, name in target_cases:
        base = suite.split("/")[-1]
        if not base.startswith(("QnnAcc_", "QnnInteg_")):
            raise ValueError(f"Unrecognized target suite: {suite}")
        evidence = [observations[identity] for identity in pairs.get((suite, name), [])]
        if not evidence:
            status = "unmapped"
        elif any(case["status"] == "drift" for case in evidence):
            status = "drift"
        elif all(case["status"] == "match" for case in evidence) and versions_match:
            status = "match"
        else:
            status = "untrusted"
        action = "skip" if status == "match" and args.mode == "compare" else "run"
        if not args.selection_complete:
            action = "unknown"
        integration = base.startswith("QnnInteg_")
        (integration_decisions if integration else decisions).append(
            {
                "integration_test_id" if integration else "accuracy_test_id": f"{suite}.{name}",
                "snapshot_test_ids": [case["test_id"] for case in evidence],
                "status": status,
                "runner_action": action,
            }
        )

    return {
        "evidence_granularity": "testcase",
        "decision_granularity": "testcase",
        "producer": {
            "source_commit_sha": args.source_commit,
            "repository": os.environ.get("GITHUB_REPOSITORY"),
            "workflow_ref": os.environ.get("GITHUB_WORKFLOW_REF"),
            "run_id": os.environ.get("GITHUB_RUN_ID"),
            "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
            "job": os.environ.get("GITHUB_JOB"),
            "workflow_sha": os.environ.get("GITHUB_SHA"),
            "qairt_version": args.qairt_version or None,
            "ort_version": args.ort_version or None,
            "golden_profile": manifest.get("golden_profile"),
            "target_htp_arch": None,
        },
        "golden_manifest": {key: manifest.get(key) for key in ("qairt_version", "ort_version", "golden_profile")},
        "versions_match": versions_match,
        "mode": args.mode,
        "selection_complete": args.selection_complete,
        "runner_exit_code": args.runner_exit,
        "snapshot_exit_code": args.snapshot_exit,
        "snapshots": snapshots,
        "accuracy_decisions": decisions,
        "integration_decisions": integration_decisions,
    }


def routing_payload_sha256(result: dict) -> str:
    payload = {key: value for key, value in result.items() if key != "payload_sha256"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_routing_result(result: dict, output: Path) -> None:
    """Finalize the artifact digest and atomically publish its JSON."""
    result["payload_sha256"] = routing_payload_sha256(result)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot-json", "snapshot-list", "manifest", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--target-list", "--accuracy-list", dest="target_list", type=Path, required=True)
    parser.add_argument("--integration-list", type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--qairt-version", default="")
    parser.add_argument("--ort-version", default="")
    parser.add_argument("--mode", choices=("compare", "force_accuracy", "generate_goldens"), required=True)
    parser.add_argument("--selection-complete", action="store_true")
    parser.add_argument("--runner-exit", type=int, required=True)
    parser.add_argument("--snapshot-exit", type=int, required=True)
    args = parser.parse_args()
    result = export_result(args)
    write_routing_result(result, args.output)


if __name__ == "__main__":
    main()
