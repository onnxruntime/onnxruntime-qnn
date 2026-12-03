"""Temporary Windows host fixture evidence; not part of PR1184."""
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import time

SOURCE = "63b6828f3c8d6c99b92fa1d417e6f0aa81254596"
ROOT = Path(__file__).resolve().parents[4]
BUILD = ROOT / "build/windows-x86_64-internal-symbols/RelWithDebInfo"
OUT = ROOT / "build/qnnep-migration/and/windows-ci"
IDS = ("And_Bool_Rank2_TruthTable", "And_Bool_Rank4_MultidirectionalBroadcast", "And_Bool_Rank2_StaticRhs")
COMPONENT = tuple("QnnUnit_And_ComponentTest.ValidatesBoolTensorContract/" + name for name in IDS)
POWER = tuple("QnnUnit_HtpPowerConfigManagerTest." + name for name in (
    "SetState_BalancedRun_TimeoutRelaxesHtp", "SetState_LeakedRunStart_TimeoutSkipsRelaxUntilDrained",
    "SetState_UnpairedRunDone_ClampsAndStillRelaxes", "SetState_ConcurrentRuns_RelaxGatedUntilLastDone",
    "Fixture_RestoresModuleStateAfterTimerTeardown",
))
NESTED = ("QnnUnit_OrtApiTest.NestedGlobalApiOverrides_RestoreEachModuleAtEachScope",)
GUARDS = tuple("QnnUnit_HtpPowerStateGuardTest." + name for name in (
    "InvalidPowerConfigIsNoOp", "SuccessfulPostRunPreventsDestructorRetry",
    "EarlyReturnWithoutPostRunRelaxesHtpOnce", "ScopeExitKeepsTimeoutGatedUntilLastRunCompletes",
    "FailedPostRunIsRetriedByDestructor",
))
THREAD = ("QnnUnit_ThreadPoolTest.WaitForQueuedJobsToFinishWaitsForEveryJob",)
ALLOWED = {".github/workflows/qualcomm-internal-coverage.yml",
           "qcom/scripts/windows/and_migration_evidence/capture.py",
           *["qcom/scripts/linux/and_migration_evidence/" + name for name in
             ("capture.py", "collect_linux_coverage.sh", "compare_lcov.py")]}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def write(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pe_machine(path):
    data = path.read_bytes()
    assert data[:2] == b"MZ"
    offset = struct.unpack_from("<I", data, 0x3C)[0]
    assert data[offset:offset + 4] == b"PE\0\0"
    return struct.unpack_from("<H", data, offset + 4)[0]


def run(args, label, env, cwd, timeout=900):
    start = time.time()
    with (OUT / (label + ".log")).open("w", encoding="utf-8") as log:
        completed = subprocess.run(args, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
    result = {"command": args, "cwd": str(cwd), "exit_code": completed.returncode, "seconds": time.time() - start}
    write(label + "-invocation.json", result)
    print(label, "exit", completed.returncode, flush=True)
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    assert (OUT.parent / "canonical-windows-build-exit.txt").read_text(encoding="utf-8-sig").strip() == "0"
    assert set(git("diff", "--name-only", SOURCE, "HEAD").splitlines()) == ALLOWED
    assert not git("status", "--porcelain=v1", "--ignore-submodules=all")
    for path in ("onnxruntime", "cmake", "qcom/build_and_test.py", "qcom/ep_build"):
        assert git("ls-tree", "-r", SOURCE, path) == git("ls-tree", "-r", "HEAD", path)
    cache_path = BUILD / "CMakeCache.txt"
    cache = cache_path.read_text(encoding="utf-8-sig")
    assert re.search(r"onnxruntime_QNN_ENABLE_INTERNAL_TEST_SYMBOLS:BOOL=ON", cache)
    source_directory = re.search(r"^CMAKE_HOME_DIRECTORY:INTERNAL=([^\r\n]+)$", cache, re.MULTILINE)
    assert source_directory and Path(source_directory.group(1)).resolve() == (ROOT / "cmake").resolve()
    candidates = [BUILD / "RelWithDebInfo/onnxruntime_provider_test.exe", BUILD / "onnxruntime_provider_test.exe"]
    found = [path for path in candidates if path.is_file()]
    assert len(found) == 1, found
    binary = found[0]
    binaries = [binary, *[binary.parent / name for name in
                        ("onnxruntime.dll", "onnxruntime_providers_qnn.dll", "onnxruntime_providers_shared.dll")]]
    assert all(path.is_file() and pe_machine(path) == 0x8664 for path in binaries)
    project_path = BUILD / "onnxruntime_provider_test.vcxproj"
    if project_path.is_file():
        project = project_path.read_text()
        assert "qnn_htp_power_config_manager_test.cc" in project and "and_test.cc" in project
    else:
        assert re.search(r"^CMAKE_GENERATOR:INTERNAL=Ninja$", cache, re.MULTILINE)
        project_path = BUILD / "build.ninja"
        project = project_path.read_text().replace("\\", "/")
        for source in ("component/builder/opbuilder/and_test.cc", "component/qnn_htp_power_config_manager_test.cc"):
            assert any(line.startswith("build ") and "onnxruntime_provider_test.dir/" in line and
                       "/onnxruntime/test/providers/qnn/" + source in line for line in project.splitlines()), source
    project_hash = sha(project_path)
    runtime_hashes = {str(path.relative_to(ROOT)): sha(path) for path in binaries}
    identity = {"source_sha": SOURCE, "validation_sha": git("rev-parse", "HEAD"), "run_id": os.environ["GITHUB_RUN_ID"],
                "source_equivalence": True, "config": "Windows x86_64 RelWithDebInfo/internal symbols",
                "build": "build_ort_windows_x86_64_internal_symbols final outer0",
                "runtime_sha256": runtime_hashes, "cache_sha256": sha(cache_path),
                "build_graph": {"path": str(project_path.relative_to(ROOT)), "sha256": project_hash},
                "platform": "Windows EXE/provider DLL host/stub contracts; no physical-device execution",
                "exclusions": "Four prepare-thread parsers are Windows ARM64-only; snapshots/Accuracy/goldens validated separately on Linux."}
    write("identity.json", identity)
    env = dict(os.environ)
    for key in ("GTEST_OUTPUT", "GTEST_FILTER", "QNN_UT_SNAPSHOT_GOLDEN_DIR", "QNN_UT_SNAPSHOT_GOLDEN_UPDATE"):
        env.pop(key, None)
    selected = (*COMPONENT, *POWER, *NESTED, *GUARDS, *THREAD)
    assert len(selected) == len(set(selected)) == 15
    assert run([str(binary), "--gtest_list_tests", "--gtest_filter=" + ":".join(selected)], "listing", env, binary.parent)["exit_code"] == 0
    listing, suite = set(), ""
    for raw in (OUT / "listing.log").read_text().splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if line and not line[0].isspace() and line.endswith("."):
            suite = line.strip()
        elif line.startswith("  ") and suite:
            listing.add(suite + line.strip())
    assert listing == set(selected), (listing, selected)
    write("registration.json", {"expected": selected, "observed": sorted(listing), "count": len(listing)})
    phases = {"component": COMPONENT, "power": POWER, "nested": NESTED, "guards": GUARDS, "thread": THREAD, "mixed": selected}
    write("capture-plan.json", phases)
    outcomes, issues = {}, []
    for label, expected in phases.items():
        try:
            invocation = run([str(binary), "--gtest_filter=" + ":".join(expected), "--gtest_output=json:" + str(OUT / (label + ".json"))], label, env, binary.parent)
            assert invocation["exit_code"] == 0
            report = json.loads((OUT / (label + ".json")).read_text())
            cases = {suite["name"] + "." + case["name"]: case for suite in report["testsuites"] for case in suite["testsuite"]}
            assert set(cases) == set(expected)
            assert all(case.get("status") == "RUN" and case.get("result") == "COMPLETED" and not case.get("failures") and not case.get("skipped") for case in cases.values())
            outcomes[label] = {"passed": len(cases), "failed": 0, "skipped": 0, "result_sha256": sha(OUT / (label + ".json"))}
        except Exception as error:
            outcomes[label] = {"valid": False, "error": str(error)}
            issues.append({"phase": label, "error": str(error)})
        write("outcomes.json", outcomes)
        assert {str(path.relative_to(ROOT)): sha(path) for path in binaries} == runtime_hashes
    assert sha(cache_path) == identity["cache_sha256"] and not git("status", "--porcelain=v1", "--ignore-submodules=all")
    assert sha(project_path) == project_hash
    write("completion.json", {"distinct_expected": 15, "overlapping_invocations": 30, "issues": issues, "execution_passed": not issues})
    if issues:
        raise RuntimeError("Failed Windows fixture phases retained; no pass claim")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        if OUT.is_dir():
            write("failure.json", {"type": type(error).__name__, "message": str(error)})
        raise
