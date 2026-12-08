#!/usr/bin/env python3
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Bounded evidence orchestration on an independent Equal validation ref."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "source-manifest.json").read_text())
RUN_ID = f"{os.environ.get('GITHUB_RUN_ID', 'local')}-{os.environ.get('GITHUB_RUN_ATTEMPT', '1')}"
ART = ROOT / "build/qnnep-migration/equal/linux-final" / RUN_ID
BUILD = ROOT / "build/linux-x86_64"
BIN = BUILD / "RelWithDebInfo"
EXE = BIN / "onnxruntime_provider_test"
GOLDENS = ART / "goldens"
STEMS = ["LogicalOpEqual4D", "LogicalOpGreater4D", "LogicalOpGreaterOrEqual4D", "LogicalOpLess4D", "LogicalOpLessOrEqual4D"]
LEGACY = [f"Qnn{backend}BackendTests.{stem}" for backend in ("CPU", "HTP") for stem in STEMS]
LEGACY += ["QnnHTPBackendTests.EqualToCast4D"]
COMPONENT = [f"QnnUnit_LogicalCompare_ComponentTest.Case/{stem}" for stem in STEMS]
SNAPSHOT = [f"QnnSnapshot_LogicalCompare_OpBuilderTest.Case/{stem}" for stem in STEMS]
SNAPSHOT += ["QnnSnapshot_LogicalCompare_SessionTest.EqualToCast4D"]
ACCURACY = [f"QnnAcc_LogicalCompare_AccuracyTest.Case/{stem}" for stem in STEMS]
ACCURACY += ["QnnAcc_LogicalCompare_Accuracy_CastTest.EqualToCast4D"]
ENHANCEMENTS = [
    "QnnAcc_LogicalCompare_Accuracy_TruthValuesTest.LogicalOpEqual4D_TruthValues",
    "QnnAcc_LogicalCompare_Accuracy_TruthValuesTest.EqualToCast4D_TruthValues",
]
SELECTORS = [
    "QnnUnit_QdqNodeGroupSelectorTest.Binary_RejectsMixedTypes",
    "QnnUnit_QdqNodeGroupSelectorTest.LogicalComparison_AcceptsMatchingTypes",
    "QnnUnit_QdqNodeGroupSelectorTest.LogicalComparison_RejectsMismatchedTypes",
]
FRAMEWORK = [
    "QnnUnit_BackendManagerTest.SetupBackend_InvalidPath_ReturnsError",
    "QnnUnit_BackendManagerTest.ReleaseDeviceAndContext_BeforeSetup_ResetsArchAndSocModel",
    "QnnUnit_BackendManagerHtpTest.SetupBackend_HTP_Succeeds",
    "QnnUnit_BackendManagerHtpTest.SetupBackend_HTP_CalledTwice_SecondCallIsNoOp",
    "QnnUnit_BackendManagerHtpTest.SetupBackend_HTP_WithVersionCheck_Succeeds",
    "QnnUnit_BackendManagerHtpTest.SetupBackend_WithIrBackendDirectly_SetsSerializerBackendType",
    "QnnUnit_BackendManagerHtpTest.SetupDevicesAndContexts_HTP_SelectsHtpArchThenResetsOnRelease",
    "QnnUnit_BackendManagerHtpTest.SetupBackend_HTP_WithBasicProfiling_Succeeds",
    "QnnUnit_BackendManagerHtpTest.SetupBackend_HTP_WithDetailedProfiling_Succeeds",
    "QnnUnit_ProviderFactoryTest.GetSupportedDevices_NpuQualcomm_CreatesEpDevice",
    "QnnUnit_ProviderFactoryTest.GetSupportedDevices_HtpHost_CreatesEpDevice",
    "QnnUnit_HtpPowerStateGuardTest.InvalidPowerConfigIsNoOp",
    "QnnUnit_HtpPowerStateGuardTest.SuccessfulPostRunPreventsDestructorRetry",
    "QnnUnit_HtpPowerStateGuardTest.EarlyReturnWithoutPostRunRelaxesHtpOnce",
    "QnnUnit_HtpPowerStateGuardTest.ScopeExitKeepsTimeoutGatedUntilLastRunCompletes",
    "QnnUnit_HtpPowerStateGuardTest.FailedPostRunIsRetriedByDestructor",
    "QnnUnit_HtpPowerConfigManagerTest.SetState_BalancedRun_TimeoutRelaxesHtp",
    "QnnUnit_HtpPowerConfigManagerTest.SetState_LeakedRunStart_TimeoutSkipsRelaxUntilDrained",
    "QnnUnit_HtpPowerConfigManagerTest.SetState_UnpairedRunDone_ClampsAndStillRelaxes",
    "QnnUnit_HtpPowerConfigManagerTest.SetState_ConcurrentRuns_RelaxGatedUntilLastDone",
    "QnnUnit_BackendManagerMultiSocTest.SetupDevicesAndContexts_DeviceCreationFailure_FreesEarlierDevices",
    "QnnUnit_BackendManagerMultiSocTest.SetupDevicesAndContexts_ContextCreationFailure_FreesPartialResources",
    "QnnUnit_BackendManagerMultiSocTest.ReleaseDeviceAndContext_FreesAllResourcesOnceAndResetsSelection",
]
INTEGRATION = [
    "QnnInteg_OrtApiTest.QDQGroup_CoversGetQDQIODefs",
    "QnnInteg_OrtApiTest.TransposeAttr_CoversOrtNodeAttrHelperFoundInt64s",
    "QnnInteg_OrtApiTest.LeakyReluAttr_CoversOrtNodeAttrHelperFoundFloat",
]
PARITY = COMPONENT + SNAPSHOT + ACCURACY
OPERATOR = PARITY + ENHANCEMENTS
EXPECTED_SKIPS = {
    "QnnUnit_ProviderFactoryTest.GetSupportedDevices_HtpHost_CreatesEpDevice":
        "This HTP-host discovery case is for ARM64 hosts.",
}
ENV = dict(os.environ)
ENV.update({"PATH": str(ROOT / "venv/bin") + ":" + ENV.get("PATH", ""),
            "LD_LIBRARY_PATH": str(BIN) + ":" + ENV.get("LD_LIBRARY_PATH", ""),
            "ORT_QNN_ENABLE_CPU_BACKEND": "1", "QNN_UT_SNAPSHOT_GOLDEN_DIR": str(GOLDENS),
            "QNN_UT_SNAPSHOT_GOLDEN_UPDATE": "0"})


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command, log, cwd=ROOT, env=None):
    started = datetime.now(timezone.utc).isoformat()
    with log.open("w") as stream:
        result = subprocess.run(command, cwd=cwd, env=env or ENV, stdout=stream, stderr=subprocess.STDOUT, check=False)
    dump(log.with_suffix(".status.json"), {"command": command, "cwd": str(cwd), "native_exit": result.returncode,
         "started_utc": started, "completed_utc": datetime.now(timezone.utc).isoformat(),
         "source_sha": CONFIG["pr_head_sha"], "evidence_sha": HEAD, "source_identity": CONFIG["source_identity"],
         "binary_sha256": BINARY_SHA})
    return result.returncode


def cases(path):
    data = json.loads(path.read_text())
    return {f"{suite['name']}.{case['name']}": case for suite in data.get("testsuites", []) for case in suite.get("testsuite", [])}


def verify(path, expected, golden_update=False):
    found = cases(path)
    if set(found) != set(expected):
        raise RuntimeError(f"Result identities differ: {path}; missing={set(expected)-set(found)}, extra={set(found)-set(expected)}")
    for name, case in found.items():
        skipped = case.get("result") == "SKIPPED" or case.get("status") == "NOTRUN"
        if case.get("failures") or case.get("result") == "FAILED":
            raise RuntimeError(f"Failed {name}: {path}")
        if golden_update:
            if not skipped or "golden updated" not in json.dumps(case).lower():
                raise RuntimeError(f"Unexpected golden-update result: {name}")
        elif name in EXPECTED_SKIPS:
            if not skipped or EXPECTED_SKIPS[name] not in json.dumps(case):
                raise RuntimeError(f"Expected profile skip missing: {name}")
        elif skipped or case.get("result") != "COMPLETED":
            raise RuntimeError(f"Did not execute successfully: {name}")
    return found


def native(label, expected, golden_update=False):
    directory = ART / label
    directory.mkdir()
    env = dict(ENV, QNN_UT_SNAPSHOT_GOLDEN_UPDATE="1" if golden_update else "0")
    result_path = directory / "results.json"
    code = run([str(EXE), "--gtest_filter=" + ":".join(expected), "--gtest_output=json:" + str(result_path)], directory / "run.log", cwd=BIN, env=env)
    verified = verify(result_path, expected, golden_update=golden_update)
    if code:
        raise RuntimeError(f"Native exit {code}: {label}")
    return verified


def capture(label, expected):
    directory = ART / label
    directory.mkdir()
    env = dict(ENV, GTEST_OUTPUT="json:" + str(directory / "results.json"))
    command = ["bash", str(HERE / "collect_linux_coverage.sh"), "--repo-root=" + str(ROOT),
               "--build-dir=" + str(BUILD), "--config=RelWithDebInfo", "--output-dir=" + str(directory),
               "--test-filter=" + ":".join(expected)]
    code = run(command, directory / "capture.log", env=env)
    verified = verify(directory / "results.json", expected)
    info = directory / "coverage_lcov_filtered.info"
    if code or not info.is_file() or not info.stat().st_size:
        raise RuntimeError(f"Invalid capture: {label}; exit={code}")
    return verified


ART.mkdir(parents=True, exist_ok=False)
GOLDENS.mkdir()
HEAD = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
subprocess.run(["git", "diff", "--exit-code", CONFIG["pr_head_sha"], "HEAD", "--", "onnxruntime", "cmake", "qcom/ep_build", "qcom/build_and_test.py", "qcom/packages.yml"], cwd=ROOT, check=True)
changed = subprocess.check_output(["git", "diff", "--name-only", CONFIG["pr_head_sha"], "HEAD"], cwd=ROOT, text=True).splitlines()
if any(path != ".github/workflows/qualcomm-internal-coverage.yml" and not path.startswith("qcom/scripts/linux/equal_migration_evidence/") for path in changed):
    raise RuntimeError("Evidence ref changed source outside its orchestration scope")
for entry in CONFIG["files"]:
    if sha(ROOT / entry["path"]) != entry["sha256"]:
        raise RuntimeError("Source hash mismatch: " + entry["path"])
if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True).strip():
    raise RuntimeError("Evidence checkout contains uncommitted tracked changes")
if (ROOT / "build/qnnep-migration/equal/canonical-build-exit.txt").read_text().strip() != "0":
    raise RuntimeError("Final canonical build outer success required")
gcno = list(BUILD.rglob("*.gcno"))
if not gcno or not EXE.is_file():
    raise RuntimeError("Instrumented binary/.gcno missing")
BINARY_SHA = sha(EXE)
listing = subprocess.check_output([str(EXE), "--gtest_list_tests"], cwd=BIN, env=ENV, text=True)
(ART / "list.log").write_text(listing)
registered, suite = set(), ""
for line in listing.splitlines():
    match = re.match(r"^(\S+)\.\s*(?:#.*)?$", line)
    if match:
        suite = match.group(1)
    elif line.startswith("  ") and suite:
        registered.add(suite + "." + line.strip().split()[0])
required = set(LEGACY + OPERATOR + SELECTORS + FRAMEWORK + INTEGRATION)
if required - registered:
    raise RuntimeError("Missing registrations: " + str(sorted(required - registered)))
dump(ART / "identity.json", {"pr_head_sha": CONFIG["pr_head_sha"], "evidence_sha": HEAD,
     "source_identity": CONFIG["source_identity"], "files": CONFIG["files"], "binary_sha256": BINARY_SHA,
     "gcno_count": len(gcno), "all_registered": len(registered), "required_registered": sorted(required),
     "profile": "Linux x86_64 RelWithDebInfo internal symbols / QAIRT2.53 / ORT1.30 / coverage",
     "golden_root": str(GOLDENS), "runner": os.environ.get("RUNNER_NAME"), "compiler_workers_available": os.cpu_count()})
dump(ART / "expected-skips.json", EXPECTED_SKIPS)

native("golden-update", SNAPSHOT, golden_update=True)
native("golden-compare", SNAPSHOT)
native("combined", OPERATOR + SELECTORS)
legacy_results = capture("legacy", LEGACY)
parity_results = capture("parity", PARITY)
capture("operator", OPERATOR)
capture("framework", FRAMEWORK + SELECTORS + INTEGRATION)
capture("union", OPERATOR + FRAMEWORK + SELECTORS + INTEGRATION)

input_pairs = []
for stem in STEMS + ["EqualToCast4D"]:
    legacy_name = "QnnHTPBackendTests." + stem
    focused_name = ("QnnAcc_LogicalCompare_Accuracy_CastTest." if stem == "EqualToCast4D" else "QnnAcc_LogicalCompare_AccuracyTest.Case/") + stem
    for input_name in ("input0", "input1"):
        key = "logical_compare_" + input_name + "_float32_bits"
        left, right = legacy_results[legacy_name][key], parity_results[focused_name][key]
        if not left or left != right:
            raise RuntimeError(f"Actual input mismatch: {stem}/{input_name}")
    input_pairs.append({"legacy": legacy_name, "focused": focused_name, "input0_bits_equal": True, "input1_bits_equal": True})
dump(ART / "input-pairs.json", input_pairs)

builder_paths = ["onnxruntime/core/providers/qnn/builder/opbuilder/simple_op_builder.cc",
                 "onnxruntime/core/providers/qnn/builder/opbuilder/cast_op_builder.cc",
                 "onnxruntime/core/providers/qnn/builder/opbuilder/base_op_builder.cc",
                 "onnxruntime/core/providers/qnn/builder/qnn_model_wrapper.cc"]
for label, baseline, candidate in [("parity", "legacy", "parity"), ("enhancement", "parity", "operator"), ("union", "legacy", "union")]:
    for scope in ("provider", "builders"):
        args = [sys.executable, str(HERE / "compare_lcov.py"), "--baseline=" + str(ART / baseline / "coverage_lcov_filtered.info"),
                "--candidate=" + str(ART / candidate / "coverage_lcov_filtered.info"), "--json-out=" + str(ART / f"coverage-{label}-{scope}.json")]
        for path in builder_paths if scope == "builders" else ["onnxruntime/core/providers/qnn/"]:
            args += ["--path=" + path]
        if run(args, ART / f"coverage-{label}-{scope}.log"):
            raise RuntimeError("LCOV comparison failed")

platform_line = re.search(r"QNN platform attributes:.*HTP arch: (\d+).*SDK version: ([^,\n]+)", (ART / "legacy/capture.log").read_text())
if not platform_line:
    raise RuntimeError("Actual HTP architecture/runtime version not observed")
dump(ART / "platform.json", {"htp_arch": int(platform_line.group(1)), "runtime_sdk_version": platform_line.group(2),
     "proof_log": "legacy/capture.log", "profile": "linux-x86_64-htp-simulator"})

route_command = ["bash", str(ROOT / "qcom/scripts/all/run_snapshot_accuracy.sh"), "--build-dir=" + str(BUILD),
                 "--filter=LogicalCompare", "--force-accuracy", "--emit-routing-result=" + str(ART / "accuracy-routing.json")]
if run(route_command, ART / "accuracy-routing.log"):
    raise RuntimeError("Maintained Accuracy runner failed")
routing_results = BIN / "snapshot_accuracy_results"
for name in ("snapshot_results.json", "accuracy_results.json"):
    shutil.copy2(routing_results / name, ART / ("routing-" + name))
verify(ART / "routing-snapshot_results.json", SNAPSHOT)
verify(ART / "routing-accuracy_results.json", ACCURACY + ENHANCEMENTS)

# Publication uses the normal full-group publisher. A filtered LogicalCompare
# package would replace the shared latest pointer with only this operator.
# Existing publisher qualification therefore rechecks all groups and retains
# only its passing groups before the standard archive/latest upload.
publisher = ["bash", str(ROOT / "qcom/scripts/linux/publish_goldens.sh"), "--build-dir=" + str(BUILD),
             "--golden-dir=" + str(GOLDENS), "--golden-profile=linux-x86_64-htp-simulator"]
if run(publisher + ["--dry-run"], ART / "qualified-golden-publisher.log"):
    raise RuntimeError("Qualified golden publisher failed")
publisher_accuracy = cases(routing_results / "accuracy_results.json")
for name in ACCURACY + ENHANCEMENTS:
    case = publisher_accuracy.get(name)
    if not case or case.get("result") != "COMPLETED" or case.get("failures"):
        raise RuntimeError("Publisher lacks current LogicalCompare Accuracy pass: " + name)
shutil.copy2(routing_results / "accuracy_results.json", ART / "publisher-accuracy-results.json")
native("pre-publication-graph-compare", SNAPSHOT)
native("pre-publication-combined", OPERATOR + SELECTORS)
if os.environ.get("EQUAL_PUBLISH_GOLDENS") == "1":
    if run(publisher + ["--skip-regen", "--publish"], ART / "golden-publication.log"):
        raise RuntimeError("Qualified golden publication failed")
    # Verify the store actually read by consumers, using the same build tuple.
    readback = ART / "published-golden-readback"
    prepare = ["bash", str(ROOT / "qcom/scripts/linux/prepare_snapshot_goldens.sh"),
               "--build-dir=" + str(BIN), "--golden-dir=" + str(readback),
               "--golden-profile=linux-x86_64-htp-simulator"]
    if run(prepare, ART / "golden-readback.log") or not (readback / "manifest.json").is_file():
        raise RuntimeError("Published golden readback is absent or disabled")
    published_manifest = json.loads((readback / "manifest.json").read_text())
    if (published_manifest.get("git_sha") != HEAD[:10] or
            "LogicalCompare" not in published_manifest.get("passing_groups", [])):
        raise RuntimeError("Published golden source/group identity mismatch")
    dump(ART / "published-golden-manifest.json", published_manifest)
    ENV["QNN_UT_SNAPSHOT_GOLDEN_DIR"] = str(readback)
native("post-publication-graph-compare", SNAPSHOT)
native("post-publication-combined", OPERATOR + SELECTORS)
dump(ART / "complete.json", {"source_sha": CONFIG["pr_head_sha"], "evidence_sha": HEAD,
     "source_identity": CONFIG["source_identity"], "legacy": len(LEGACY), "parity": len(PARITY),
     "operator": len(OPERATOR), "combined": len(OPERATOR + SELECTORS), "framework": len(FRAMEWORK + SELECTORS + INTEGRATION),
     "input_pairs": len(input_pairs), "actual_htp_arch": int(platform_line.group(1)),
     "golden_publication_requested": os.environ.get("EQUAL_PUBLISH_GOLDENS") == "1",
     "note": "Raw LCOV attribution remains agent reviewed; mechanical capture success alone is not no-loss proof."})
print(json.dumps({"artifact_root": str(ART), "legacy": 11, "parity": 17, "operator": 19, "combined": 22,
                  "framework": len(FRAMEWORK + SELECTORS + INTEGRATION), "input_pairs": 6}))
