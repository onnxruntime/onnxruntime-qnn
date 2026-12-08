#!/usr/bin/env python3
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT
"""Replay immutable PR-built archives without changing production or test source."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "source-manifest.json").read_text())
parser = argparse.ArgumentParser()
parser.add_argument("--arch", choices=["x86_64_ubuntu_22_04", "aarch64_manylinux_2_34"], required=True)
parser.add_argument("--archive-run-id", required=True)
args = parser.parse_args()
ART = ROOT / "build/qnnep-migration/equal/archive-replay" / os.environ["GITHUB_RUN_ID"]
ART.mkdir(parents=True, exist_ok=False)


def dump(name, value):
    (ART / name).write_text(json.dumps(value, indent=2) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def api(suffix):
    request = urllib.request.Request("https://api.github.com/repos/onnxruntime/onnxruntime-qnn/" + suffix,
                                     headers={"Authorization": "Bearer " + os.environ["GH_TOKEN"],
                                              "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


build_run = api("actions/runs/" + args.archive_run_id)
jobs = api("actions/runs/" + args.archive_run_id + "/jobs?per_page=100")
assert build_run["head_sha"] == CONFIG["pr_head_sha"]
assert any(job["name"].startswith("build-linux-" + args.arch) and job["conclusion"] == "success"
           for job in jobs["jobs"]), "Archive requires successful exact-PR-source canonical build"
dump("build-run.json", build_run)
dump("build-jobs.json", jobs)
head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
subprocess.run(["git", "diff", "--exit-code", CONFIG["pr_head_sha"], "HEAD", "--", "onnxruntime", "cmake",
                "qcom/ep_build", "qcom/build_and_test.py", "qcom/packages.yml"], cwd=ROOT, check=True)
allowed = {".github/workflows/qualcomm-internal-coverage.yml",
           ".github/workflows/qualcomm-internal-build-and-test-single-os.yml"}
changed = subprocess.check_output(["git", "diff", "--name-only", CONFIG["pr_head_sha"], "HEAD"], cwd=ROOT, text=True).splitlines()
assert all(path in allowed or path.startswith("qcom/scripts/linux/equal_migration_evidence/") for path in changed)
for entry in CONFIG["files"]:
    assert sha(ROOT / entry["path"]) == entry["sha256"], entry["path"]
# No compilation occurs on this replay runner. Pre-existing initialized submodules
# can differ from checkout's gitlinks; retain that status while requiring every
# superproject tracked source and orchestration file to be clean.
tracked_status = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True)
dump("checkout-status.json", {"all_tracked_status": tracked_status,
                              "submodule_worktrees_used_for_build": False})
clean_status = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no", "--ignore-submodules=all"],
                                       cwd=ROOT, text=True)
assert not clean_status.strip(), clean_status
assert platform.machine().lower() in ({"aarch64", "arm64"} if args.arch.startswith("aarch64") else {"x86_64", "amd64"})
archive = ROOT / "build" / ("onnxruntime-tests-linux-" + args.arch + "-internal-symbols.tar.bz2")
unpacked = ART / "unpacked"
unpacked.mkdir()
prefix = "build/linux-" + args.arch + "-internal-symbols/Release"
with tarfile.open(archive, "r:bz2") as bundle:
    members = [member for member in bundle if member.name == prefix or member.name.startswith(prefix + "/")]
    assert members
    for member in members:
        target = (unpacked / member.name).resolve()
        assert target.is_relative_to(unpacked.resolve())
        assert not member.isdev() and not member.isfifo()
        if member.issym() or member.islnk():
            link_target = (target.parent / member.linkname).resolve() if member.issym() else (unpacked / member.linkname).resolve()
            assert link_target.is_relative_to(unpacked.resolve())
    bundle.extractall(unpacked, members=members)
BIN = unpacked / prefix
EXE = BIN / "onnxruntime_provider_test"
assert EXE.is_file()
env = dict(os.environ)
env.update({"LD_LIBRARY_PATH": str(BIN) + ":" + env.get("LD_LIBRARY_PATH", ""),
            "ORT_QNN_ENABLE_CPU_BACKEND": "1", "QNN_UT_SNAPSHOT_GOLDEN_DIR": str(ART / "goldens"),
            "QNN_UT_SNAPSHOT_GOLDEN_UPDATE": "0"})
(ART / "goldens").mkdir()
stems = ["LogicalOpEqual4D", "LogicalOpGreater4D", "LogicalOpGreaterOrEqual4D", "LogicalOpLess4D", "LogicalOpLessOrEqual4D"]
legacy = ["Qnn" + backend + "BackendTests." + stem for backend in ("CPU", "HTP") for stem in stems]
legacy += ["QnnHTPBackendTests.EqualToCast4D"]
component = ["QnnUnit_LogicalCompare_ComponentTest.Case/" + stem for stem in stems]
snapshot = ["QnnSnapshot_LogicalCompare_OpBuilderTest.Case/" + stem for stem in stems]
snapshot += ["QnnSnapshot_LogicalCompare_SessionTest.EqualToCast4D"]
accuracy = ["QnnAcc_LogicalCompare_AccuracyTest.Case/" + stem for stem in stems]
accuracy += ["QnnAcc_LogicalCompare_Accuracy_CastTest.EqualToCast4D"]
enhancements = ["QnnAcc_LogicalCompare_Accuracy_TruthValuesTest.LogicalOpEqual4D_TruthValues",
                "QnnAcc_LogicalCompare_Accuracy_TruthValuesTest.EqualToCast4D_TruthValues"]
selectors = ["QnnUnit_QdqNodeGroupSelectorTest.Binary_RejectsMixedTypes",
             "QnnUnit_QdqNodeGroupSelectorTest.LogicalComparison_AcceptsMatchingTypes",
             "QnnUnit_QdqNodeGroupSelectorTest.LogicalComparison_RejectsMismatchedTypes"]
listing = subprocess.check_output([str(EXE), "--gtest_list_tests"], cwd=BIN, env=env, text=True)
(ART / "list.log").write_text(listing)
registered, suite = set(), ""
for line in listing.splitlines():
    match = re.match(r"^(\S+)\.\s*(?:#.*)?$", line)
    if match:
        suite = match.group(1)
    elif line.startswith("  ") and suite:
        registered.add(suite + "." + line.strip().split()[0])
assert not set(legacy + component + snapshot + accuracy + enhancements + selectors) - registered
identity = {"source_sha": CONFIG["pr_head_sha"], "evidence_sha": head, "source_identity": CONFIG["source_identity"],
            "archive_run_id": args.archive_run_id, "archive_sha256": sha(archive), "binary_sha256": sha(EXE),
            "host_arch": platform.machine(), "profile": "Linux " + args.arch + " Release internal symbols",
            "runner": os.environ.get("RUNNER_NAME"), "started_utc": datetime.now(timezone.utc).isoformat()}
dump("identity.json", identity)


def execute(label, names, update=False):
    result_path = ART / (label + ".json")
    run_env = dict(env)
    run_env["QNN_UT_SNAPSHOT_GOLDEN_UPDATE"] = "1" if update else "0"
    command = [str(EXE), "--gtest_filter=" + ":".join(names), "--gtest_output=json:" + str(result_path)]
    with (ART / (label + ".log")).open("w") as stream:
        result = subprocess.run(command, cwd=BIN, env=run_env, stdout=stream, stderr=subprocess.STDOUT)
    dump(label + ".status.json", {**identity, "command": command, "native_exit": result.returncode})
    assert result.returncode == 0, label
    data = json.loads(result_path.read_text())
    cases = {suite["name"] + "." + case["name"]: case for suite in data["testsuites"] for case in suite["testsuite"]}
    assert set(cases) == set(names), label
    assert all(not case.get("failures") for case in cases.values()), label
    return cases


legacy_cases = execute("legacy", legacy)
platform_match = re.search(r"QNN platform attributes:.*HTP arch: (\d+).*SDK version: ([^,\n]+)", (ART / "legacy.log").read_text())
assert platform_match, "Actual HTP architecture and SDK version required"
htp_arch = int(platform_match.group(1))
skip_policy = args.arch.startswith("aarch64") and htp_arch <= 68
expected_reason = "FP16/FP32 HTP test skipped on architecture <= 68"


def verify(cases, skipped_names=(), update=False):
    for name, case in cases.items():
        skipped = case.get("result") == "SKIPPED" or case.get("status") == "NOTRUN"
        if update:
            assert skipped and "golden updated" in json.dumps(case).lower(), name
        elif name in skipped_names:
            assert skipped and expected_reason in json.dumps(case), name
        else:
            assert not skipped and case.get("result") == "COMPLETED", name


verify(legacy_cases, [name for name in legacy if name.startswith("QnnHTP")] if skip_policy else [])
verify(execute("golden-update", snapshot, update=True), update=True)
verify(execute("golden-compare", snapshot))
combined_cases = execute("combined", component + snapshot + accuracy + enhancements + selectors)
verify(combined_cases, accuracy + enhancements if skip_policy else [])
input_pairs = []
for stem, focused_name in zip(stems + ["EqualToCast4D"], accuracy):
    legacy_name = "QnnHTPBackendTests." + stem
    if not skip_policy:
        for input_name in ("input0", "input1"):
            key = "logical_compare_" + input_name + "_float32_bits"
            assert legacy_cases[legacy_name][key] == combined_cases[focused_name][key]
    input_pairs.append({"legacy": legacy_name, "focused": focused_name,
                        "actual_input_bits": "not generated: preserved helper skip" if skip_policy else "matched",
                        "expected_skip": skip_policy, "reason": expected_reason if skip_policy else None})
dump("input-pairs.json", input_pairs)
dump("complete.json", {**identity, "actual_htp_arch": htp_arch, "runtime_sdk_version": platform_match.group(2),
                       "legacy_passed": 5 if skip_policy else 11, "legacy_expected_skips": 6 if skip_policy else 0,
                       "combined_passed": 14 if skip_policy else 22, "combined_expected_skips": 8 if skip_policy else 0,
                       "graph_compared": 6, "goldens": "local tuple only; Linux publisher evidence is separate"})
print(json.dumps(json.loads((ART / "complete.json").read_text())))
