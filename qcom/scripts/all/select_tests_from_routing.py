# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Select local Accuracy and Integration from the current invocation's verdict JSON."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from export_snapshot_routing import (
    GOLDEN_PROFILE,
    paired_graphs,
    parse_test_list,
    partition_targets,
    read_gtest_report,
    routing_identity,
    routing_payload_sha256,
)


def routing_only_failure(path: Path, exit_code: int) -> bool:
    if exit_code not in (0, 1):
        return False  # crashes, timeouts, and setup errors are not golden drift
    try:
        data = read_gtest_report(path)
        failures = [
            failure
            for suite in data["testsuites"]
            for case in suite.get("testsuite", [])
            for failure in case.get("failures", [])
        ]
        if exit_code == 0:
            return not failures
        return bool(failures) and all(
            isinstance(failure, dict)
            and isinstance(failure.get("failure"), str)
            and ("QNN_SNAPSHOT_DRIFT" in failure["failure"] or "QNN_GOLDEN_ABSENT" in failure["failure"])
            for failure in failures
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def check_graph_partners(snapshot_list: Path, target_list: Path, integration_list: Path | None = None) -> None:
    """Retain missing-partner setup failures; ambiguous pairs cannot authorize skips."""
    snapshots = parse_test_list(snapshot_list.read_text(encoding="utf-8"))
    targets = parse_test_list(target_list.read_text(encoding="utf-8"))
    if integration_list is not None:
        targets += parse_test_list(integration_list.read_text(encoding="utf-8"))
    target_identities = {routing_identity(suite, name) for suite, name in targets}
    target_identities.discard(None)
    missing = []
    for suite, name in snapshots:
        identity = routing_identity(suite, name)
        if identity is not None and identity not in target_identities:
            missing.append(f"{suite}.{name}")
    if missing:
        raise ValueError("Missing executable Accuracy or Integration partners for Snapshots: " + "; ".join(missing))


def check_accuracy_completeness(snapshot_list: Path, accuracy_list: Path, integration_list: Path | None = None) -> None:
    """Compatibility alias for callers using the former Accuracy-only name."""
    check_graph_partners(snapshot_list, accuracy_list, integration_list)


def select_cases(result: dict, cases: list[tuple[str, str]], source_commit: str, qairt: str, ort: str) -> list[str]:
    if routing_payload_sha256(result) != result.get("payload_sha256"):
        raise ValueError("Routing verdict digest mismatch")
    identities = [f"{suite}.{name}" for suite, name in cases]
    evidence = [(case, "accuracy_test_id") for case in result["accuracy_decisions"]]
    evidence += [(case, "integration_test_id") for case in result.get("integration_decisions", [])]
    for case, field in evidence:
        if (
            not isinstance(case.get(field), str)
            or case.get("status") not in ("match", "drift", "untrusted", "unmapped")
            or not isinstance(case.get("snapshot_test_ids"), list)
            or any(not isinstance(identity, str) for identity in case["snapshot_test_ids"])
        ):
            raise ValueError("Malformed target evidence")
        base = case[field].split(".", 1)[0].split("/")[-1]
        if not base.startswith("QnnAcc_" if field == "accuracy_test_id" else "QnnInteg_"):
            raise ValueError("Target evidence tier mismatch")
    decisions = {case[field]: case for case, field in evidence}
    if len(decisions) != len(evidence) or set(decisions) != set(identities):
        raise ValueError("Routing verdict does not cover the registered target universe")
    producer = result["producer"]
    manifest = result["golden_manifest"]
    profile = manifest.get("golden_profile")
    same_invocation = all(
        producer.get(field) == os.environ[environment]
        for field, environment in (
            ("repository", "GITHUB_REPOSITORY"),
            ("workflow_ref", "GITHUB_WORKFLOW_REF"),
            ("run_id", "GITHUB_RUN_ID"),
            ("run_attempt", "GITHUB_RUN_ATTEMPT"),
            ("job", "GITHUB_JOB"),
        )
        if environment in os.environ
    )
    trusted = (
        same_invocation
        and producer.get("source_commit_sha") == source_commit
        and bool(qairt)
        and bool(ort)
        and producer.get("qairt_version") == manifest.get("qairt_version") == qairt
        and producer.get("ort_version") == manifest.get("ort_version") == ort
        and isinstance(profile, str)
        and GOLDEN_PROFILE.fullmatch(profile) is not None
        and producer.get("golden_profile") == profile
        and result.get("versions_match") is True
        and result.get("selection_complete") is True
        and result.get("mode") == "compare"
        and result.get("decision_granularity") == "testcase"
        and result.get("runner_exit_code") == 0
        and result.get("snapshot_exit_code") in (0, 1)
    )
    if not trusted:
        return identities
    if any(
        not isinstance(case.get("test_id"), str)
        or case.get("status") not in ("match", "drift", "untrusted")
        or not case["test_id"].split(".", 1)[0].split("/")[-1].startswith("QnnSnapshot_")
        for case in result["snapshots"]
    ):
        raise ValueError("Malformed Snapshot evidence")
    snapshots = {case["test_id"]: case["status"] for case in result["snapshots"]}
    if len(snapshots) != len(result["snapshots"]):
        raise ValueError("Duplicate Snapshot evidence")
    pairs = paired_graphs([tuple(identity.split(".", 1)) for identity in snapshots], cases)
    required = {f"{suite}.{name}": set(graphs) for (suite, name), graphs in pairs.items()}
    selected = []
    for identity in identities:
        decision = decisions[identity]
        expected = required.get(identity, set())
        paired = decision.get("snapshot_test_ids", [])
        match = (
            decision.get("status") == "match"
            and bool(expected)
            and len(paired) == len(set(paired))
            and set(paired) == expected
            and all(snapshots[test_id] == "match" for test_id in expected)
        )
        if not match:
            selected.append(identity)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verdict", type=Path)
    parser.add_argument("--target-list", "--accuracy-list", dest="target_list", type=Path)
    parser.add_argument("--integration-list", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--source-commit", default="")
    parser.add_argument("--qairt-version", default="")
    parser.add_argument("--ort-version", default="")
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--snapshot-list", type=Path)
    parser.add_argument(
        "--check-graph-partners", "--check-accuracy-completeness", dest="check_graph_partners", action="store_true"
    )
    parser.add_argument("--partition-targets", action="store_true")
    parser.add_argument("--ordinary-integration-output", type=Path)
    parser.add_argument("--routed-only", action="store_true")
    parser.add_argument("--snapshot-json", type=Path)
    parser.add_argument("--snapshot-exit", type=int, default=0)
    parser.add_argument("--check-snapshot-exit", action="store_true")
    args = parser.parse_args()
    if args.check_snapshot_exit:
        raise SystemExit(0 if routing_only_failure(args.snapshot_json, args.snapshot_exit) else 1)
    if args.check_graph_partners:
        check_graph_partners(args.snapshot_list, args.target_list, args.integration_list)
        return
    cases = parse_test_list(args.target_list.read_text(encoding="utf-8"))
    if args.integration_list is not None:
        cases += parse_test_list(args.integration_list.read_text(encoding="utf-8"))
    if args.partition_targets:
        graphs = parse_test_list(args.snapshot_list.read_text(encoding="utf-8"))
        ordinary, routed = partition_targets(graphs, cases)
        args.ordinary_integration_output.write_text(
            ":".join(ordinary) or "QnnAcc_ZZZ_NoCasesSelected.None", encoding="utf-8"
        )
        args.output.write_text(":".join(routed) or "QnnAcc_ZZZ_NoCasesSelected.None", encoding="utf-8")
        return
    if not cases:
        raise ValueError("No registered target tests")
    result = json.loads(args.verdict.read_text(encoding="utf-8"))
    graphs = None
    if args.snapshot_list is not None:
        graphs = parse_test_list(args.snapshot_list.read_text(encoding="utf-8"))
        registered = {f"{suite}.{name}" for suite, name in graphs}
        observed = [case["test_id"] for case in result["snapshots"]]
        if len(observed) != len(set(observed)) or set(observed) != registered:
            raise ValueError("Routing verdict does not cover the registered Snapshot universe")
    if args.routed_only and graphs is None:
        parser.error("--routed-only requires --snapshot-list for ordinary Integration ownership")
    selected = select_cases(result, cases, args.source_commit, args.qairt_version, args.ort_version)
    ordinary = []
    if args.routed_only:
        ordinary, _ = partition_targets(graphs, cases)
        selected = [identity for identity in selected if identity not in set(ordinary)]
    args.output.write_text(":".join(selected) or "QnnAcc_ZZZ_NoCasesSelected.None", encoding="utf-8")
    if args.summary:
        routed_count = len(cases) - len(ordinary)
        args.summary.write_text(
            f"Target routing: {routed_count} cases; run {len(selected)}, skip {routed_count - len(selected)}; ordinary Integration {len(ordinary)}\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
